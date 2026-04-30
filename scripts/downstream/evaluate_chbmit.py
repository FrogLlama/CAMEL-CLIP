
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
import argparse
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    classification_report
)
from tqdm import tqdm

from config import *
from camelclip.models.clip_model_channel_aware import CBraModCLIPChannelAware, CBraModCLIPChannelAwareSeparate
from camelclip.models.classifier import EEGClassifier
from camelclip.datasets.chbmit_dataset import CHBMITDataset
from camelclip.utils.helpers import set_seed


def load_clip_model(checkpoint_path: str):
    """
    Load CLIP model from checkpoint, auto-detecting model type (standard vs separate).
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    is_separate = any('fusion_fc' in key for key in state_dict.keys())

    if is_separate:
        print("  Detected: Separate Encoding Model")
        clip_model = CBraModCLIPChannelAwareSeparate.load_from_checkpoint(checkpoint_path)
        return clip_model, 'separate'
    else:
        print("  Detected: Standard Channel-Aware Model")
        clip_model = CBraModCLIPChannelAware.load_from_checkpoint(checkpoint_path)
        return clip_model, 'standard'


class EEGEncoderWrapper(torch.nn.Module):
    """Wrapper for Channel-Aware EEG encoder"""
    def __init__(self, eeg_branch, channel_names, per_channel_dim):
        super().__init__()
        self.eeg_branch = eeg_branch
        self.channel_names = channel_names
        self.per_channel_dim = per_channel_dim

    def forward(self, x):
        batch_size = x.shape[0]
        channel_names_batch = [self.channel_names] * batch_size
        return self.eeg_branch(x, channel_names_batch)


def main():
    parser = argparse.ArgumentParser(description='Evaluate CHB-MIT classifier (Channel-Aware CLIP)')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained classifier checkpoint')
    parser.add_argument('--clip_checkpoint', type=str, default=None,
                        help='Path to original CLIP checkpoint (for reconstructing encoder)')
    parser.add_argument('--data_dir', type=str, default=CHBMIT_DATA_DIR)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    set_seed(args.seed)

    print(f"\n{'='*60}")
    print(f"CHB-MIT Evaluation (Seizure Detection)")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"{'='*60}\n")

    device = torch.device(f'cuda:{args.gpu}')

    # Load checkpoint
    print("Loading checkpoint...")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    hparams = checkpoint.get('hyper_parameters', {})
    state_dict = checkpoint['state_dict']

    # Get encoder output dim from checkpoint
    encoder_output_dim = hparams.get('encoder_output_dim', 16 * 32)  # 16 channels * 32 per-channel dim
    print(f"Encoder output dim: {encoder_output_dim}")

    # Reconstruct encoder
    # Option 1: Use CLIP checkpoint if provided
    if args.clip_checkpoint:
        print(f"Loading CLIP model from {args.clip_checkpoint}")
        clip_model, model_type = load_clip_model(args.clip_checkpoint)
        eeg_encoder = EEGEncoderWrapper(
            clip_model.eeg_branch,
            CHBMIT_CHANNELS,
            clip_model.per_channel_dim
        )
    else:
        # Option 2: Extract encoder state dict from classifier checkpoint
        print("Extracting encoder from classifier checkpoint...")
        # Filter encoder-related keys
        encoder_state = {}
        for k, v in state_dict.items():
            if k.startswith('encoder.'):
                new_k = k.replace('encoder.', '')
                encoder_state[new_k] = v

        # Need to reconstruct the encoder architecture
        # This is simplified - in practice you might need the CLIP checkpoint
        raise NotImplementedError(
            "Reconstructing encoder from classifier checkpoint alone is not supported. "
            "Please provide --clip_checkpoint to load the CLIP model."
        )

    # Create classifier
    print("Creating classifier model...")
    classifier = EEGClassifier(
        eeg_encoder=eeg_encoder,
        n_classes=1,  # Binary seizure detection with BCE
        encoder_output_dim=encoder_output_dim,
        freeze_encoder=True,
        lr=1e-4,
        weight_decay=5e-2,
        dropout=0.1,
        task_name='seizure',
        loss_type='bce',
        hidden_dims=CLASSIF_HIDDEN_DIMS,
    )

    # Load state dict
    classifier.load_state_dict(state_dict)
    classifier.to(device)
    classifier.eval()
    print("✓ Model loaded")

    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = CHBMITDataset(args.data_dir, split='test')
    print(f"Test samples: {len(test_dataset)}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=CHBMITDataset.collate_fn,
        pin_memory=True,
    )

    # Evaluate
    print("\nEvaluating...")
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            eeg_batch, labels, _ = batch
            eeg_batch = eeg_batch.to(device)
            labels = labels.to(device)

            logits = classifier(eeg_batch)
            probs = torch.sigmoid(logits).squeeze()

            all_preds.extend((probs > 0.5).cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_probs.extend(probs.cpu().numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Compute metrics
    acc = accuracy_score(all_labels, all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)

    try:
        auc = roc_auc_score(all_labels, all_probs)
        ap = average_precision_score(all_labels, all_probs)
    except:
        auc = 0.5
        ap = 0.0

    # Results
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"AUC-ROC: {auc:.4f}")
    print(f"Average Precision: {ap:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
    print(f"  FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")

    # Sensitivity and Specificity
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"\nSensitivity (Recall): {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")

    print(f"\nLabel distribution:")
    print(f"  True: non-seizure={np.sum(all_labels==0)}, seizure={np.sum(all_labels==1)}")
    print(f"  Pred: non-seizure={np.sum(all_preds==0)}, seizure={np.sum(all_preds==1)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
