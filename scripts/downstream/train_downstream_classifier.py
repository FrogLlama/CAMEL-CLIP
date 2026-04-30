
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import argparse
import pandas as pd
from datetime import datetime
import wandb
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from torch.utils.data import DataLoader

from config import *
from camelclip.models.clip_model_channel_aware import (
    CBraModCLIPChannelAware,
    CBraModCLIPChannelAwareSeparate,
    CBraModCLIPChannelAwareSeparateV2G,
)
from camelclip.models.classifier import EEGClassifier
from camelclip.datasets.tuab_dataset import LabeledTUABDataset
from camelclip.datasets.chbmit_dataset import CHBMITDataset
from camelclip.datasets.mumtaz_dataset import MumtazDataset
from camelclip.utils.helpers import set_seed, worker_init_fn


class EEGEncoderWrapper(torch.nn.Module):
    """
    Wrapper for Channel-Aware EEG encoder.
    Extracts EEG embeddings using the eeg_branch from CBraModCLIPChannelAware.
    Works for both standard and Separate encoding models.
    """
    def __init__(self, clip_model, channel_names):
        super().__init__()
        self.eeg_branch = clip_model.eeg_branch
        self.channel_names = channel_names
        self.per_channel_dim = clip_model.per_channel_dim

    def forward(self, x):
        """
        Args:
            x: (B, C, P, S) EEG patches

        Returns:
            (B, C × per_channel_dim) EEG embeddings
        """
        batch_size = x.shape[0]
        # Create channel_names batch
        channel_names_batch = [self.channel_names] * batch_size
        # Get embeddings from eeg_branch
        eeg_emb = self.eeg_branch(x, channel_names_batch)
        return eeg_emb


def load_clip_model(checkpoint_path: str):
    """
    Load CLIP model from checkpoint, auto-detecting model type.

    Args:
        checkpoint_path: Path to checkpoint file

    Returns:
        Tuple of (clip_model, model_type)
        model_type: 'standard', 'separate', or 'v2g'
    """
    # Load checkpoint to check model type
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)

    is_v2g = any('report_global_proj' in key for key in state_dict.keys())
    is_separate = any('fusion_fc' in key for key in state_dict.keys())

    if is_v2g:
        print("  Detected: V2G (Separate + Global) Model")
        clip_model = CBraModCLIPChannelAwareSeparateV2G.load_from_checkpoint(checkpoint_path, strict=False)
        return clip_model, 'v2g'
    elif is_separate:
        print("  Detected: V2 (Separate Encoding) Model")
        clip_model = CBraModCLIPChannelAwareSeparate.load_from_checkpoint(checkpoint_path, strict=False)
        return clip_model, 'separate'
    else:
        print("  Detected: Standard Channel-Aware Model")
        clip_model = CBraModCLIPChannelAware.load_from_checkpoint(checkpoint_path, strict=False)
        return clip_model, 'standard'


def main():
    parser = argparse.ArgumentParser(description='Fine-tune EEG Classifier (Channel-Aware CLIP)')

    # Data
    parser.add_argument('--dataset', type=str, default='TUAB',
                        choices=['TUAB', 'CHBMIT', 'MUMTAZ'])
    parser.add_argument('--task_name', type=str, default='pathological',
                        choices=['pathological', 'age', 'gender', 'under_50',
                                 'medication', 'seizure', 'depression'],
                        help='Classification task')
    parser.add_argument('--data_split', type=str, default='train',
                        help='Data folder (train or eval)')
    parser.add_argument('--split_ratio', type=float, default=TUAB_SPLIT_RATIO)
    parser.add_argument('--split_seed', type=int, default=TUAB_SPLIT_SEED)
    parser.add_argument('--stratified', action='store_true', default=TUAB_STRATIFIED_SPLIT)
    parser.add_argument('--batch_size', type=int, default=CLASSIF_BATCH_SIZE)
    parser.add_argument('--num_workers', type=int, default=CLASSIF_NUM_WORKERS)

    # Model
    parser.add_argument('--clip_checkpoint', type=str, required=True,
                        help='Path to pretrained Channel-Aware CLIP checkpoint')
    parser.add_argument('--freeze_encoder', action='store_true',
                        help='Freeze encoder for linear probing')
    parser.add_argument('--n_classes', type=int, default=None,
                        help='Number of classes (auto-detected from task)')

    # Training
    parser.add_argument('--max_epochs', type=int, default=CLASSIF_MAX_EPOCHS)
    parser.add_argument('--lr', type=float, default=CLASSIF_LR)
    parser.add_argument('--weight_decay', type=float, default=CLASSIF_WEIGHT_DECAY)
    parser.add_argument('--dropout', type=float, default=CLASSIF_DROPOUT)
    parser.add_argument('--multi_lr', action='store_true', default=CLASSIF_MULTI_LR)
    parser.add_argument('--lr_classifier_multiplier', type=float,
                        default=CLASSIF_LR_CLASSIFIER_MULTIPLIER)
    parser.add_argument('--seeds', type=int, nargs='+', default=[CLASSIF_SEED],
                        help='Random seeds for training (multiple seeds for evaluation)')
    parser.add_argument('--output_csv', type=str, default=None,
                        help='Output CSV path (auto-generated if not specified)')

    # Loss function
    parser.add_argument('--loss_type', type=str, default='bce',
                        choices=['bce', 'focal'])
    parser.add_argument('--focal_alpha', type=float, default=0.99)
    parser.add_argument('--focal_gamma', type=float, default=2.0)

    # Device
    parser.add_argument('--gpu', type=int, default=0)

    # Logging
    parser.add_argument('--project', type=str, default='CABRA-CLIP-Classification')
    parser.add_argument('--name', type=str, default='classifier')

    args = parser.parse_args()

    # Validate task and dataset compatibility
    if args.task_name == 'seizure' and args.dataset != 'CHBMIT':
        raise ValueError("Task 'seizure' is only available for CHBMIT dataset")
    if args.task_name == 'depression' and args.dataset != 'MUMTAZ':
        raise ValueError("Task 'depression' is only available for MUMTAZ dataset")

    # Auto-detect n_classes
    if args.n_classes is None:
        if args.task_name in ['seizure', 'depression']:
            args.n_classes = 1  # Binary with BCE
        elif args.task_name in ['pathological', 'gender', 'under_50', 'medication']:
            args.n_classes = 2  # Binary with CE
        elif args.task_name == 'age':
            args.n_classes = 1  # Regression
        else:
            raise ValueError(f"Unknown task_name: {args.task_name}")

    # Determine if this is a regression task
    is_regression = (args.n_classes == 1 and args.task_name == 'age')

    print(f"\n{'='*60}")
    print(f"Task: {args.task_name}")
    print(f"Dataset: {args.dataset}")
    print(f"N_classes: {args.n_classes}")
    print(f"Seeds: {args.seeds}")
    print(f"{'='*60}\n")

    setup_directories()

    # Get dataset-specific channel names
    if args.dataset == 'TUAB':
        channel_names = TUAB_CHANNELS
    elif args.dataset == 'CHBMIT':
        channel_names = CHBMIT_CHANNELS
    else:  # MUMTAZ
        channel_names = MUMTAZ_CHANNELS

    # Prepare results storage
    all_results = []

    # Generate output CSV path if not specified
    if args.output_csv is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        seeds_str = "_".join(map(str, args.seeds))
        csv_filename = f"{args.dataset}_{args.task_name}_seeds_{seeds_str}_{timestamp}.csv"
        args.output_csv = os.path.join(RESULTS_DIR, csv_filename)

    # Run training for each seed
    for seed_idx, seed in enumerate(args.seeds):
        print(f"\n{'#'*60}")
        print(f"# SEED {seed} ({seed_idx+1}/{len(args.seeds)})")
        print(f"{'#'*60}\n")

        set_seed(seed)

        # Load CLIP model (auto-detect standard vs separate)
        print(f"Loading Channel-Aware CLIP model from {args.clip_checkpoint}")
        clip_model, model_type = load_clip_model(args.clip_checkpoint)
        clip_model.eval()

        # Create EEG encoder wrapper
        eeg_encoder = EEGEncoderWrapper(clip_model, channel_names)
        print(f"EEG encoder wrapper created")
        print(f"  Channel names: {channel_names[:3]}... ({len(channel_names)} channels)")
        print(f"  Per-channel dim: {eeg_encoder.per_channel_dim}")

        # Auto-detect encoder output dimension
        with torch.no_grad():
            n_channels = len(channel_names)
            if args.dataset == 'TUAB':
                dummy_input = torch.randn(1, n_channels, TUAB_NUM_PATCHES, TUAB_PATCH_SIZE)
            elif args.dataset == 'CHBMIT':
                dummy_input = torch.randn(1, n_channels, CHBMIT_NUM_PATCHES, CHBMIT_PATCH_SIZE)
            else:  # MUMTAZ
                dummy_input = torch.randn(1, n_channels, MUMTAZ_NUM_PATCHES, MUMTAZ_PATCH_SIZE)

            dummy_input = dummy_input.to(next(eeg_encoder.parameters()).device)
            dummy_output = eeg_encoder(dummy_input)
            encoder_output_dim = dummy_output.shape[1]

        print(f"✓ Auto-detected encoder_output_dim: {encoder_output_dim}")

        # Free memory (delete text branch)
        del clip_model.text_branch
        torch.cuda.empty_cache()
        print("✓ Text branch removed from memory")

        # Load datasets
        print(f"\nLoading {args.dataset} dataset...")
        if args.dataset == 'TUAB':
            train_dataset = LabeledTUABDataset(
                TUAB_PREPROCESSED_DIR,
                split=args.data_split,
                mode='train',
                task_name=args.task_name,
                split_ratio=args.split_ratio,
                split_seed=args.split_seed,
                stratified=args.stratified
            )
            val_dataset = LabeledTUABDataset(
                TUAB_PREPROCESSED_DIR,
                split=args.data_split,
                mode='val',
                task_name=args.task_name,
                split_ratio=args.split_ratio,
                split_seed=args.split_seed,
                stratified=args.stratified
            )
            # Test set: use 'eval' split
            test_dataset = LabeledTUABDataset(
                TUAB_PREPROCESSED_DIR,
                split='eval',
                mode='all',
                task_name=args.task_name,
            )
            collate_fn = LabeledTUABDataset.collate_fn
        elif args.dataset == 'CHBMIT':
            train_dataset = CHBMITDataset(CHBMIT_DATA_DIR, split='train')
            val_dataset = CHBMITDataset(CHBMIT_DATA_DIR, split='val')
            test_dataset = CHBMITDataset(CHBMIT_DATA_DIR, split='test')
            collate_fn = CHBMITDataset.collate_fn
        else:  # MUMTAZ
            train_dataset = MumtazDataset(MUMTAZ_LMDB_PATH, split='train')
            val_dataset = MumtazDataset(MUMTAZ_LMDB_PATH, split='val')
            test_dataset = MumtazDataset(MUMTAZ_LMDB_PATH, split='test')
            collate_fn = MumtazDataset.collate_fn

        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            worker_init_fn=worker_init_fn,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            worker_init_fn=worker_init_fn,
        )

        # Test loader (for final evaluation)
        test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            worker_init_fn=worker_init_fn,
        )

        print(f"  Train samples: {len(train_dataset)}")
        print(f"  Val samples: {len(val_dataset)}")
        print(f"  Test samples: {len(test_dataset)}")

        # Classifier model
        print("\nInitializing classifier...")
        print(f"  Encoder mode: {'FROZEN' if args.freeze_encoder else 'TRAINABLE'}")

        model = EEGClassifier(
            eeg_encoder=eeg_encoder,
            n_classes=args.n_classes,
            encoder_output_dim=encoder_output_dim,
            freeze_encoder=args.freeze_encoder,
            lr=args.lr,
            weight_decay=args.weight_decay,
            dropout=args.dropout,
            multi_lr=args.multi_lr,
            lr_classifier_multiplier=args.lr_classifier_multiplier,
            task_name=args.task_name,
            loss_type=args.loss_type,
            focal_alpha=args.focal_alpha,
            focal_gamma=args.focal_gamma,
            hidden_dims=CLASSIF_HIDDEN_DIMS,
        )

        # Callbacks
        checkpoint_callback = ModelCheckpoint(
            dirpath=MODELS_DIR,
            filename=f'{args.dataset}_{args.task_name}_seed{seed}_{{epoch}}-{{val/loss:.4f}}',
            monitor='val/loss',
            mode='min',
            save_top_k=1,
        )

        lr_monitor = LearningRateMonitor(logging_interval='step')

        # Logger (reinit=True to create separate runs for each seed)
        wandb_logger = WandbLogger(
            project=args.project,
            name=f"{args.name}_seed{seed}",
            save_dir=LOGS_DIR,
            reinit=True,
        )

        # Trainer
        trainer = Trainer(
            default_root_dir=RESULTS_DIR,
            accelerator="gpu",
            devices=[args.gpu],
            max_epochs=args.max_epochs,
            logger=wandb_logger,
            callbacks=[checkpoint_callback, lr_monitor],
            deterministic=True,
            benchmark=False,
        )

        # Train
        print("\nStarting training...")
        trainer.fit(model, train_loader, val_loader)

        # Evaluate on test set using best checkpoint (selected by val/loss)
        print("\nEvaluating on test set (using best checkpoint)...")
        best_ckpt_path = checkpoint_callback.best_model_path
        print(f"  Best checkpoint: {best_ckpt_path}")
        test_results = trainer.test(model, test_loader, ckpt_path=best_ckpt_path, verbose=False)

        # Extract metrics from test results
        if test_results:
            metrics = test_results[0]
        else:
            metrics = {}

        # Build result dict for this seed
        result = {
            'dataset': args.dataset,
            'task': args.task_name,
            'seed': seed,
            'freeze_encoder': args.freeze_encoder,
            'lr': args.lr,
            'max_epochs': args.max_epochs,
            'batch_size': args.batch_size,
        }

        if is_regression:
            # Regression metrics
            result['mae'] = metrics.get('test/mae', None)
            result['mse'] = metrics.get('test/mse', None)
            result['rmse'] = metrics.get('test/rmse', None)
        else:
            # Classification metrics
            result['accuracy'] = metrics.get('test/acc', None)
            result['balanced_accuracy'] = metrics.get('test/balanced_acc', None)
            result['auroc'] = metrics.get('test/auroc', None)
            result['auc_pr'] = metrics.get('test/auc_pr', None)
            result['precision'] = metrics.get('test/precision', None)
            result['recall'] = metrics.get('test/recall', None)
            result['f1'] = metrics.get('test/f1', None)
            result['specificity'] = metrics.get('test/specificity', None)
            result['sensitivity'] = metrics.get('test/sensitivity', None)

        all_results.append(result)

        # Save intermediate results (in case of crash)
        df = pd.DataFrame(all_results)
        df.to_csv(args.output_csv, index=False)
        print(f"✓ Intermediate results saved to {args.output_csv}")

        # Cleanup for next seed
        wandb.finish()  # Close current wandb run before starting next seed
        del model, trainer, eeg_encoder, clip_model
        torch.cuda.empty_cache()

    # Final summary
    print(f"\n{'='*60}")
    print(f"FINAL SUMMARY")
    print(f"{'='*60}")

    df = pd.DataFrame(all_results)

    if is_regression:
        # Regression summary
        print(f"\nMAE: {df['mae'].mean():.4f} ± {df['mae'].std():.4f}")
        print(f"MSE: {df['mse'].mean():.4f} ± {df['mse'].std():.4f}")
        print(f"RMSE: {df['rmse'].mean():.4f} ± {df['rmse'].std():.4f}")
    else:
        # Classification summary
        if 'accuracy' in df.columns and df['accuracy'].notna().any():
            print(f"\nAccuracy:          {df['accuracy'].mean():.4f} ± {df['accuracy'].std():.4f}")
        if 'balanced_accuracy' in df.columns and df['balanced_accuracy'].notna().any():
            print(f"Balanced Accuracy: {df['balanced_accuracy'].mean():.4f} ± {df['balanced_accuracy'].std():.4f}")
        if 'auroc' in df.columns and df['auroc'].notna().any():
            print(f"AUROC:             {df['auroc'].mean():.4f} ± {df['auroc'].std():.4f}")
        if 'auc_pr' in df.columns and df['auc_pr'].notna().any():
            print(f"AUC-PR:            {df['auc_pr'].mean():.4f} ± {df['auc_pr'].std():.4f}")
        if 'f1' in df.columns and df['f1'].notna().any():
            print(f"F1 Score:          {df['f1'].mean():.4f} ± {df['f1'].std():.4f}")

    # Save final CSV
    df.to_csv(args.output_csv, index=False)
    print(f"\n✅ Results saved to {args.output_csv}")

    # Also add mean and std row to CSV
    if len(args.seeds) > 1:
        summary_df = df.copy()
        mean_row = {'dataset': args.dataset, 'task': args.task_name, 'seed': 'mean'}
        std_row = {'dataset': args.dataset, 'task': args.task_name, 'seed': 'std'}

        numeric_cols = df.select_dtypes(include=['float64', 'float32', 'int64', 'int32']).columns
        numeric_cols = [c for c in numeric_cols if c != 'seed']

        for col in numeric_cols:
            if col in df.columns and df[col].notna().any():
                mean_row[col] = df[col].mean()
                std_row[col] = df[col].std()

        summary_df = pd.concat([df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
        summary_df.to_csv(args.output_csv, index=False)
        print(f"✅ Summary (mean/std) added to CSV")

    print("\n✅ All training complete!")


if __name__ == "__main__":
    main()
