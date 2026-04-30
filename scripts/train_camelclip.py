#!/usr/bin/env python
# CAMEL-CLIP Training Script

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set tokenizers parallelism to avoid fork warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn.functional as F
import numpy as np
import random
import argparse
from tqdm import tqdm
from pytorch_lightning import Trainer, LightningModule
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from torch.utils.data import DataLoader
from typing import List, Tuple, Optional, Dict

from config import *
from camelclip.models.clip_model_channel_aware import CAMELCLIP
from camelclip.datasets.tuab_dataset_channel_aware import TUABDatasetCAMELCLIP
from camelclip.utils.helpers import set_seed, worker_init_fn
from camelclip.utils.zeroshot_callback import ZeroShotEvalCallbackCAMELCLIP

# Channel exclusion presets for unseen channel generalization testing
CHANNEL_EXCLUDE_PRESETS = {
    'temporal': ['T3', 'T4', 'T5', 'T6'],  # Temporal lobe channels
    'left_hemisphere': ['FP1', 'F3', 'C3', 'P3', 'O1', 'F7', 'T3', 'T5'],  # All left channels
    'occipital': ['O1', 'O2'],  # Visual processing area
    'midline': ['FZ', 'CZ', 'PZ'],  # Midline channels (no laterality)
    'frontal': ['FP1', 'FP2', 'F3', 'F4', 'F7', 'F8', 'FZ'],  # Frontal lobe channels
}


def get_channels_to_exclude(args) -> List[str]:
    """
    Get list of channel short names to exclude based on arguments.

    Returns:
        List of channel short names (e.g., ['T3', 'T4', 'T5', 'T6'])
    """
    exclude_channels = []

    # From preset
    if args.exclude_channel_preset:
        preset_channels = CHANNEL_EXCLUDE_PRESETS.get(args.exclude_channel_preset, [])
        exclude_channels.extend(preset_channels)

    # From explicit list
    if args.exclude_channels:
        exclude_channels.extend(args.exclude_channels)

    # Remove duplicates while preserving order
    seen = set()
    unique_channels = []
    for ch in exclude_channels:
        if ch not in seen:
            seen.add(ch)
            unique_channels.append(ch)

    return unique_channels


def filter_channels_by_exclusion(
    full_channel_list: List[str],
    exclude_short_names: List[str]
) -> Tuple[List[str], List[int]]:
    """
    Filter channel list by excluding specified channels.

    Args:
        full_channel_list: Full channel names (e.g., ['EEG T3-REF', 'EEG T4-REF', ...])
        exclude_short_names: Short names to exclude (e.g., ['T3', 'T4'])

    Returns:
        Tuple of (filtered_channels, kept_indices)
    """
    from camelclip.utils.channel_text import parse_short_name

    filtered_channels = []
    kept_indices = []

    for i, ch in enumerate(full_channel_list):
        short_name = parse_short_name(ch)
        if short_name not in exclude_short_names:
            filtered_channels.append(ch)
            kept_indices.append(i)

    return filtered_channels, kept_indices




def main():
    parser = argparse.ArgumentParser(description='Train Channel-Aware CBraMod-CLIP CAMELCLIP (Dual-Level Contrastive)')

    # Data
    parser.add_argument('--data_dir', type=str, default=TUAB_PREPROCESSED_DIR,
                        help=f'Path to preprocessed TUAB data (default: {TUAB_PREPROCESSED_DIR})')
    parser.add_argument('--split_ratio', type=float, default=TUAB_SPLIT_RATIO,
                        help=f'Train ratio for dynamic split (default: {TUAB_SPLIT_RATIO})')
    parser.add_argument('--split_seed', type=int, default=TUAB_SPLIT_SEED,
                        help=f'Seed for splitting (default: {TUAB_SPLIT_SEED})')
    parser.add_argument('--batch_size', type=int, default=CLIP_BATCH_SIZE,
                        help=f'Batch size (default: {CLIP_BATCH_SIZE})')
    parser.add_argument('--num_workers', type=int, default=CLIP_NUM_WORKERS,
                        help=f'Number of data loader workers (default: {CLIP_NUM_WORKERS})')

    # Channel Augmentation
    parser.add_argument('--channel_shuffle', action='store_true',
                        help='Enable channel shuffling (batch-level, random per batch)')
    parser.add_argument('--no_channel_shuffle', action='store_true',
                        help='Disable channel shuffling (default)')
    parser.add_argument('--channel_drop_prob', type=float, default=0.3,
                        help='Channel drop probability')
    parser.add_argument('--channel_drop_max_ratio', type=float, default=0.5,
                        help='Maximum ratio of channels to drop (default: 0.5)')
    parser.add_argument('--no_channel_dropout', action='store_true',
                        help='Disable channel dropout completely')

    parser.add_argument('--section_drop_prob', type=float, default=0.0,
                        help='Section dropout probability (0=disabled, 0.8 recommended)')

    # Model
    parser.add_argument('--per_channel_dim', type=int, default=CHANNEL_EMB_DIM,
                        help=f'Per-channel embedding dimension (default: {CHANNEL_EMB_DIM})')
    parser.add_argument('--global_dim', type=int, default=64,
                        help='Global embedding dimension (default: 64, 2x per_channel_dim)')
    parser.add_argument('--eeg_emb_dim', type=int, default=CBRAMOD_D_MODEL,
                        help=f'EEG encoder embedding dimension (default: {CBRAMOD_D_MODEL})')
    parser.add_argument('--eeg_n_layer', type=int, default=CBRAMOD_N_LAYER,
                        help=f'Number of transformer layers (default: {CBRAMOD_N_LAYER})')
    parser.add_argument('--freeze_eeg', action='store_true',
                        help='Freeze EEG encoder')
    parser.add_argument('--freeze_text', action='store_true', default=True,
                        help='Freeze text encoder (default: True)')
    parser.add_argument('--train_text', action='store_true',
                        help='Train text encoder (overrides --freeze_text)')
    parser.add_argument('--text_chunk_size', type=int, default=TEXT_CHUNK_SIZE,
                        help=f'Text encoding chunk size (default: {TEXT_CHUNK_SIZE})')

    # Training
    parser.add_argument('--max_epochs', type=int, default=CLIP_MAX_EPOCHS,
                        help=f'Maximum epochs (default: {CLIP_MAX_EPOCHS})')
    parser.add_argument('--lr', type=float, default=CLIP_LR,
                        help=f'Learning rate (default: {CLIP_LR})')
    parser.add_argument('--lr_eeg_frac', type=float, default=CLIP_LR_EEG_FRAC,
                        help=f'EEG encoder LR fraction (default: {CLIP_LR_EEG_FRAC})')
    parser.add_argument('--weight_decay', type=float, default=CLIP_WEIGHT_DECAY,
                        help=f'Weight decay (default: {CLIP_WEIGHT_DECAY})')
    parser.add_argument('--temperature', type=float, default=CLIP_TEMPERATURE,
                        help=f'Contrastive loss temperature (default: {CLIP_TEMPERATURE})')
    parser.add_argument('--seed', type=int, default=CLIP_SEED,
                        help=f'Random seed (default: {CLIP_SEED})')

    parser.add_argument('--channel_loss_weight', type=float, default=0.5,
                        help='Weight for channel-level contrastive loss (default: 0.5)')
    parser.add_argument('--num_sampled_channels', type=int, default=3,
                        help='Number of channels to sample per sample for channel loss (default: 3)')

    # DCL Loss (Decoupled Contrastive Learning)
    parser.add_argument('--use_dcl_loss', action='store_true',
                        help='Use DCL (Decoupled Contrastive Learning) loss.')

    # Device
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU device ID (default: 0)')
    parser.add_argument('--precision', type=str, default='16-mixed',
                        choices=['32', '16-mixed', 'bf16-mixed'],
                        help='Training precision (default: 16-mixed)')

    # Logging
    parser.add_argument('--project', type=str, default='CAMEL-CLIP',
                        help='WandB project name')
    parser.add_argument('--name', type=str, default=None,
                        help='Run name (default: auto-generated)')
    parser.add_argument('--results_dir', type=str, default=RESULTS_DIR,
                        help=f'Results directory (default: {RESULTS_DIR})')
    parser.add_argument('--log_every_n_steps', type=int, default=CLIP_LOG_EVERY_N_STEPS,
                        help=f'Log every N steps (default: {CLIP_LOG_EVERY_N_STEPS})')
    parser.add_argument('--no_wandb', action='store_true',
                        help='Disable WandB logging')

    # Checkpoint
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--no_early_stopping', action='store_true',
                        help='Disable early stopping (enabled by default)')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                        help='Early stopping patience (default: 10)')

    # Pretrained EEG Encoder
    parser.add_argument('--eeg_pretrained', type=str, default=None,
                        help='Path to pretrained EEG encoder weights (CBraMod checkpoint)')

    # Channel Holdout (for unseen channel generalization testing)
    parser.add_argument('--exclude_channels', type=str, nargs='+', default=None,
                        help='List of channel names to exclude from training (e.g., T3 T4 T5 T6)')
    parser.add_argument('--exclude_channel_preset', type=str, default=None,
                        choices=['temporal', 'left_hemisphere', 'occipital', 'midline', 'frontal'],
                        help='Preset channel groups to exclude')

    parser.add_argument('--no_zeroshot_eval', action='store_true',
                        help='Disable zero-shot evaluation during training')
    parser.add_argument('--zeroshot_every_n_epochs', type=int, default=1,
                        help='Zero-shot evaluation frequency (default: 1)')
    parser.add_argument('--zeroshot_samples', type=int, default=1000,
                        help='Number of samples for zero-shot eval (default: 1000)')
    parser.add_argument('--n_synthetic_reports', type=int, default=100,
                        help='Number of synthetic reports per class for ensemble (default: 100)')

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Enable TF32
    torch.set_float32_matmul_precision('medium')

    # Setup directories
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(os.path.join(args.results_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(args.results_dir, 'logs'), exist_ok=True)

    # Determine trainable flags
    eeg_trainable = not args.freeze_eeg
    text_trainable = args.train_text and not args.freeze_text

    # Channel augmentation settings
    channel_shuffle = args.channel_shuffle and not args.no_channel_shuffle
    channel_drop_prob = 0.0 if args.no_channel_dropout else args.channel_drop_prob

    # Channel exclusion for unseen channel generalization testing
    exclude_channel_names = get_channels_to_exclude(args)
    if exclude_channel_names:
        filtered_channels, kept_indices = filter_channels_by_exclusion(
            TUAB_CHANNELS, exclude_channel_names
        )
        training_channels = filtered_channels
        excluded_channels_full = [TUAB_CHANNELS[i] for i in range(len(TUAB_CHANNELS)) if i not in kept_indices]
        num_training_channels = len(training_channels)
    else:
        training_channels = TUAB_CHANNELS
        excluded_channels_full = []
        kept_indices = list(range(len(TUAB_CHANNELS)))
        num_training_channels = len(TUAB_CHANNELS)

    print("=" * 60)
    print("CAMEL-CLIP Training")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Channel shuffle: {channel_shuffle}")
    print(f"Channel drop prob: {channel_drop_prob}")
    print(f"Channel drop max ratio: {args.channel_drop_max_ratio}")
    print(f"Section drop prob: {args.section_drop_prob}")
    print(f"Per-channel dim: {args.per_channel_dim}")
    print(f"Global dim: {args.global_dim}")

    # Channel exclusion info
    if exclude_channel_names:
        print("-" * 60)
        print("CHANNEL HOLDOUT MODE (Unseen Channel Generalization Test)")
        print(f"  Excluded channels: {exclude_channel_names}")
        print(f"  Excluded (full names): {excluded_channels_full}")
        print(f"  Training channels: {num_training_channels}/{len(TUAB_CHANNELS)}")
        print(f"  Training channel list: {[ch.split()[1].split('-')[0] for ch in training_channels]}")
        total_dim = num_training_channels * args.per_channel_dim + args.global_dim
        print(f"  Expected embedding dim: {num_training_channels} x {args.per_channel_dim} + {args.global_dim} = {total_dim}")
    else:
        total_dim = TUAB_N_CHANS * args.per_channel_dim + args.global_dim
        print(f"Expected embedding dim: {TUAB_N_CHANS} x {args.per_channel_dim} + {args.global_dim} = {total_dim}")

    print(f"EEG trainable: {eeg_trainable}")
    print(f"Text trainable: {text_trainable}")
    print(f"Learning rate: {args.lr}")
    print(f"Max epochs: {args.max_epochs}")
    print(f"Channel loss weight: {args.channel_loss_weight}")
    print(f"Num sampled channels: {args.num_sampled_channels}")
    print(f"DCL loss: {args.use_dcl_loss}")
    if args.eeg_pretrained:
        print(f"EEG pretrained: {args.eeg_pretrained}")
    print("-" * 60)
    print("CAMELCLIP Architecture: Dual Contrastive Loss + Global Embedding")
    print("  - Loss 1: Report-level contrastive (full vector + global)")
    print("  - Loss 2: Channel-level contrastive (per-channel vector, NO global)")
    print("  - EEG Global: Attention Pooling over channels at d_model(200d)")
    print("  - Text Global: Report-only projection")
    if args.use_dcl_loss:
        print("  - DCL mode: Positives EXCLUDED from denominator")
    else:
        print("  - Standard InfoNCE: Positives included in denominator")
    print("=" * 60)

    # Create datasets
    print("\nLoading datasets (CAMELCLIP mode)...")
    train_dataset = TUABDatasetCAMELCLIP(
        data_dir=args.data_dir,
        split='train',
        mode='train',
        split_ratio=args.split_ratio,
        split_seed=args.split_seed,
        channel_shuffle=channel_shuffle,
        channel_names=training_channels,
    )

    val_dataset = TUABDatasetCAMELCLIP(
        data_dir=args.data_dir,
        split='train',
        mode='val',
        split_ratio=args.split_ratio,
        split_seed=args.split_seed,
        channel_shuffle=False,
        channel_names=training_channels,
    )

    # Create collate functions
    train_collate_fn = TUABDatasetCAMELCLIP.make_collate_fn(
        channel_shuffle=channel_shuffle,
        channel_drop_prob=channel_drop_prob,
        channel_drop_max_ratio=args.channel_drop_max_ratio,
    )
    val_collate_fn = TUABDatasetCAMELCLIP.collate_fn

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=train_collate_fn,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=val_collate_fn,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    # Create model
    print("\nCreating model (CAMELCLIP with Global Embedding)...")
    model = CAMELCLIP(
        # EEG
        eeg_emb_dim=args.eeg_emb_dim,
        eeg_num_patches=TUAB_NUM_PATCHES,
        eeg_patch_size=TUAB_PATCH_SIZE,
        eeg_n_layer=args.eeg_n_layer,
        eeg_trainable=eeg_trainable,
        # Text
        text_model_name=CLINICALBERT_MODEL,
        text_trainable=text_trainable,
        # Channel-Aware
        per_channel_dim=args.per_channel_dim,
        global_dim=args.global_dim,
        text_chunk_size=args.text_chunk_size,
        # Training
        lr=args.lr,
        lr_eeg_frac=args.lr_eeg_frac,
        weight_decay=args.weight_decay,
        temperature=args.temperature,
        # Section Dropout
        section_drop_prob=args.section_drop_prob,
        # Channel Loss
        channel_loss_weight=args.channel_loss_weight,
        num_sampled_channels=args.num_sampled_channels,
        # DCL Loss
        use_dcl_loss=args.use_dcl_loss,
    )

    # Load pretrained EEG encoder weights if provided
    if args.eeg_pretrained:
        print(f"\n{'=' * 60}")
        print("Loading pretrained EEG encoder weights")
        print(f"{'=' * 60}")
        print(f"Path: {args.eeg_pretrained}")

        eeg_ckpt = torch.load(args.eeg_pretrained, map_location='cpu')

        if 'state_dict' in eeg_ckpt:
            eeg_state_dict = eeg_ckpt['state_dict']
        elif 'model_state_dict' in eeg_ckpt:
            eeg_state_dict = eeg_ckpt['model_state_dict']
        else:
            eeg_state_dict = eeg_ckpt

        eeg_encoder = model.eeg_branch.encoder
        current_state_dict = eeg_encoder.state_dict()
        current_keys = set(current_state_dict.keys())

        common_prefixes = ['model.', 'encoder.', 'eeg_encoder.', 'eeg_branch.encoder.', '']
        best_prefix = ''
        best_match_count = 0

        for prefix in common_prefixes:
            match_count = 0
            for k in eeg_state_dict.keys():
                stripped_key = k[len(prefix):] if k.startswith(prefix) else k
                if stripped_key in current_keys:
                    match_count += 1
            if match_count > best_match_count:
                best_match_count = match_count
                best_prefix = prefix

        if best_prefix:
            print(f"Auto-detected key prefix: '{best_prefix}'")
            new_state_dict = {}
            for k, v in eeg_state_dict.items():
                if k.startswith(best_prefix):
                    new_state_dict[k[len(best_prefix):]] = v
                else:
                    new_state_dict[k] = v
            eeg_state_dict = new_state_dict

        compatible_state_dict = {}
        for k, v in eeg_state_dict.items():
            if k in current_state_dict and v.shape == current_state_dict[k].shape:
                compatible_state_dict[k] = v

        eeg_encoder.load_state_dict(compatible_state_dict, strict=False)
        print(f"Loaded {len(compatible_state_dict)}/{len(current_state_dict)} parameters")
        print(f"{'=' * 60}\n")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    fusion_params = sum(p.numel() for p in model.text_branch.fusion_fc.parameters())
    global_proj_params = sum(p.numel() for p in model.text_branch.report_global_proj.parameters())
    eeg_global_params = sum(p.numel() for p in model.eeg_branch.global_pooling.parameters())
    eeg_global_params += sum(p.numel() for p in model.eeg_branch.global_proj.parameters())
    print(f"Fusion FC parameters: {fusion_params:,}")
    print(f"Text Global Proj parameters: {global_proj_params:,}")
    print(f"EEG Global (pooling + proj) parameters: {eeg_global_params:,}")

    # Load checkpoint if provided
    if args.checkpoint:
        print(f"\nLoading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        model.load_state_dict(checkpoint['state_dict'], strict=False)
        print("Checkpoint loaded!")

    # Setup WandB logger
    if not args.no_wandb:
        # Generate run name with channel exclusion info if applicable
        if exclude_channel_names:
            exclude_suffix = f"_excl-{args.exclude_channel_preset or '-'.join(exclude_channel_names[:3])}"
            run_name = args.name or f"camelclip_g{args.global_dim}_ch{args.channel_loss_weight}_dim{args.per_channel_dim}_lr{args.lr}{exclude_suffix}"
        else:
            run_name = args.name or f"camelclip_g{args.global_dim}_ch{args.channel_loss_weight}_dim{args.per_channel_dim}_lr{args.lr}"

        # Add channel exclusion info to config
        wandb_config = vars(args).copy()
        wandb_config['excluded_channels'] = exclude_channel_names
        wandb_config['excluded_channels_full'] = excluded_channels_full
        wandb_config['training_channels'] = training_channels
        wandb_config['num_training_channels'] = num_training_channels

        logger = WandbLogger(
            project=args.project,
            name=run_name,
            save_dir=os.path.join(args.results_dir, 'logs'),
            config=wandb_config,
        )
    else:
        logger = None

    # Zero-shot evaluation callback
    zeroshot_enabled = not args.no_zeroshot_eval
    if zeroshot_enabled:
        zeroshot_callback = ZeroShotEvalCallbackCAMELCLIP(
            val_dataset=val_dataset,
            eval_every_n_epochs=args.zeroshot_every_n_epochs,
            num_samples=args.zeroshot_samples,
            n_synthetic_reports=args.n_synthetic_reports,
            device=f'cuda:{args.gpu}',
        )
        print(f"Zero-shot evaluation enabled (every {args.zeroshot_every_n_epochs} epochs)")

    # Setup callbacks
    if zeroshot_enabled:
        checkpoint_callback = ModelCheckpoint(
            dirpath=os.path.join(args.results_dir, 'models'),
            filename='camelclip_{epoch:02d}_{zeroshot/mean_bacc:.4f}',
            monitor='zeroshot/mean_bacc',
            mode='max',
            save_top_k=3,
            save_last=True,
        )
    else:
        checkpoint_callback = ModelCheckpoint(
            dirpath=os.path.join(args.results_dir, 'models'),
            filename='camelclip_{epoch:02d}_{val/loss:.4f}',
            monitor='val/loss',
            mode='min',
            save_top_k=3,
            save_last=True,
        )

    callbacks = [
        checkpoint_callback,
        LearningRateMonitor(logging_interval='step'),
    ]

    if zeroshot_enabled:
        callbacks.append(zeroshot_callback)

    if not args.no_early_stopping:
        if zeroshot_enabled:
            callbacks.append(
                EarlyStopping(
                    monitor='zeroshot/mean_bacc',
                    patience=args.early_stopping_patience,
                    mode='max',
                    verbose=True,
                )
            )
        else:
            callbacks.append(
                EarlyStopping(
                    monitor='val/loss',
                    patience=args.early_stopping_patience,
                    mode='min',
                    verbose=True,
                )
            )

    # Create trainer
    trainer = Trainer(
        max_epochs=args.max_epochs,
        accelerator='gpu',
        devices=[args.gpu],
        precision=args.precision,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=args.log_every_n_steps,
        gradient_clip_val=1.0,
        enable_progress_bar=True,
    )

    # Train
    print("\n" + "=" * 60)
    print("Starting training CAMELCLIP (Dual Contrastive Loss + Global)...")
    print("=" * 60)

    trainer.fit(model, train_loader, val_loader)

    # Save final model
    final_path = os.path.join(args.results_dir, 'models', 'camelclip_final.ckpt')
    trainer.save_checkpoint(final_path)
    print(f"\nFinal model saved to: {final_path}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best val loss: {trainer.callback_metrics.get('val/loss', 'N/A')}")
    if zeroshot_enabled:
        print(f"Best zeroshot mean_bacc: {trainer.callback_metrics.get('zeroshot/mean_bacc', 'N/A')}")
    print("=" * 60)


if __name__ == '__main__':
    main()
