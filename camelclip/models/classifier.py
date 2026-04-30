
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from sklearn.metrics import (
    balanced_accuracy_score, accuracy_score,
    roc_auc_score, average_precision_score,
    precision_score, recall_score,
    f1_score, confusion_matrix
)
import numpy as np


class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification with severe class imbalance

    Reference: Lin et al. "Focal Loss for Dense Object Detection" (2017)
    https://arxiv.org/abs/1708.02002

    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

    where:
    - p_t is the model's estimated probability for the true class
    - α_t is the weighting factor for class t (handles class imbalance)
    - γ (gamma) is the focusing parameter (reduces loss for well-classified examples)

    For CHB-MIT seizure detection (150:1 imbalance):
    - gamma=2.0: Focus on hard examples
    - alpha=0.99: Weight positive class higher (or use n_neg/n_total)
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Weight for positive class (0-1). Higher = more weight on positive class
                   For CHB-MIT: recommend 0.99 (n_neg/n_total) or 0.75-0.9
            gamma: Focusing parameter. Higher = more focus on hard examples
                   Recommended: 2.0 (standard), try 1.0-3.0
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        Args:
            logits: (B,) raw model outputs (before sigmoid)
            targets: (B,) binary labels (0 or 1)

        Returns:
            focal_loss: scalar
        """
        # Get probabilities
        probs = torch.sigmoid(logits)

        # Get probabilities for true class (p_t)
        # If target=1: p_t = prob, if target=0: p_t = 1-prob
        targets_float = targets.float()
        p_t = targets_float * probs + (1 - targets_float) * (1 - probs)

        # Focal term: (1 - p_t)^gamma
        focal_term = (1 - p_t) ** self.gamma

        # Cross entropy term: -log(p_t)
        ce_term = -torch.log(p_t.clamp(min=1e-8))  # Clamp to avoid log(0)

        # Alpha weighting
        # If target=1: alpha_t = alpha, if target=0: alpha_t = 1-alpha
        alpha_t = targets_float * self.alpha + (1 - targets_float) * (1 - self.alpha)

        # Focal loss
        loss = alpha_t * focal_term * ce_term

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class EEGClassifier(pl.LightningModule):
    """
    EEG / 
    CLIP   + / 

    Supports:
    - Binary classification with BCE (seizure, depression): n_classes=1, BCEWithLogitsLoss (following CBraMod)
    - Binary/Multi-class classification with CE: n_classes >= 2, CrossEntropyLoss
    - Regression (age): n_classes=1, MSELoss, task_name='age'
    """
    def __init__(
        self,
        eeg_encoder,
        n_classes=2,
        encoder_output_dim=64,
        freeze_encoder=True,
        lr=1e-4,
        weight_decay=1e-5,
        dropout=0.5,  # Dropout rate for classifier head
        multi_lr=True,  # Use different LR for encoder and classifier
        lr_classifier_multiplier=5.0,  # Classifier LR multiplier
        task_name='pathological',  # Added to distinguish seizure from age regression
        loss_type='bce',  # 'bce' or 'focal' for seizure task
        focal_alpha=0.99,  # For focal loss: weight for positive class (recommend 0.99 for CHB-MIT)
        focal_gamma=2.0,   # For focal loss: focusing parameter
        hidden_dims=[64],  # Hidden layer dimensions (e.g., [128, 64] for 3-layer)
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['eeg_encoder'])

        self.encoder = eeg_encoder
        self.n_classes = n_classes
        self.freeze_encoder = freeze_encoder
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.multi_lr = multi_lr
        self.lr_classifier_multiplier = lr_classifier_multiplier
        self.task_name = task_name
        self.loss_type = loss_type
        self.hidden_dims = hidden_dims
        self.is_regression = (n_classes == 1 and task_name == 'age')
        self.is_binary_bce = (task_name in ['seizure', 'depression'])  # Use BCE for seizure and depression

        # Initialize Focal Loss if needed
        if self.is_binary_bce and loss_type == 'focal':
            self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
            print(f"Using Focal Loss with alpha={focal_alpha}, gamma={focal_gamma}")

        # For PyTorch Lightning 2.0+ API
        self.validation_step_outputs = []
        self.test_step_outputs = []

        # Freeze encoder if needed
        if self.freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            # Set encoder to eval mode (important for BN, Dropout, etc.)
            self.encoder.eval()

        # Classification/Regression head
        # For seizure (BCEWithLogitsLoss): output shape (B,)
        # For other tasks: output shape (B, n_classes)
        output_dim = 1 if self.is_binary_bce else n_classes

        # Build classifier dynamically based on hidden_dims
        layers = []
        input_dim = encoder_output_dim

        for hidden_dim in self.hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
            ])
            input_dim = hidden_dim

        # Final output layer
        layers.append(nn.Linear(input_dim, output_dim))

        self.classifier = nn.Sequential(*layers)

        # Print architecture
        arch_str = f"{encoder_output_dim}"
        for dim in self.hidden_dims:
            arch_str += f" -> {dim}"
        arch_str += f" -> {output_dim}"
        print(f"Classifier architecture: {arch_str}")

    def forward(self, x):
        """
        Args:
            x: (B, C, P, S) EEG patches

        Returns:
            logits: (B, n_classes) for classification/regression
                   (B,) for seizure task (BCEWithLogitsLoss)
        """
        # Get EEG embeddings
        # If encoder is frozen, ensure it stays in eval mode (for BN, Dropout)
        if self.freeze_encoder:
            self.encoder.eval()

        with torch.set_grad_enabled(not self.freeze_encoder):
            eeg_emb = self.encoder(x)  # From CLIP model's eeg_encoder + projection + pooling

        # Classify
        logits = self.classifier(eeg_emb)

        # For seizure (BCEWithLogitsLoss): squeeze to (B,)
        if self.is_binary_bce:
            logits = logits.squeeze(-1)

        return logits

    def training_step(self, batch, batch_idx):
        x, y, _ = batch
        logits = self(x)

        if self.is_regression:
            # Regression: MSE loss
            loss = F.mse_loss(logits.squeeze(-1), y)
            # MAE for logging
            mae = F.l1_loss(logits.squeeze(-1), y)
            self.log("train/loss", loss, prog_bar=True)
            self.log("train/mae", mae, prog_bar=True)
        elif self.is_binary_bce:
            # Binary classification (seizure): BCEWithLogitsLoss or Focal Loss
            if self.loss_type == 'focal':
                loss = self.focal_loss(logits, y)
            else:  # 'bce'
                loss = F.binary_cross_entropy_with_logits(logits, y.float())
            # Accuracy
            preds = (torch.sigmoid(logits) > 0.5).long()
            acc = (preds == y).float().mean()
            self.log("train/loss", loss, prog_bar=True)
            self.log("train/acc", acc, prog_bar=True)
        else:
            # Multi-class classification: CE loss
            loss = F.cross_entropy(logits, y)
            # Accuracy
            preds = torch.argmax(logits, dim=1)
            acc = (preds == y).float().mean()
            self.log("train/loss", loss, prog_bar=True)
            self.log("train/acc", acc, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y, _ = batch
        logits = self(x)

        if self.is_regression:
            # Regression: MSE loss
            loss = F.mse_loss(logits.squeeze(-1), y)
            mae = F.l1_loss(logits.squeeze(-1), y)
            self.log("val/loss", loss, prog_bar=True)
            self.log("val/mae", mae, prog_bar=True)
            preds = logits.squeeze(-1)
        elif self.is_binary_bce:
            # Binary classification (seizure): BCEWithLogitsLoss or Focal Loss
            if self.loss_type == 'focal':
                loss = self.focal_loss(logits, y)
            else:  # 'bce'
                loss = F.binary_cross_entropy_with_logits(logits, y.float())
            preds = (torch.sigmoid(logits) > 0.5).long()
            acc = (preds == y).float().mean()
            self.log("val/loss", loss, prog_bar=True)
            self.log("val/acc", acc, prog_bar=True)
        else:
            # Multi-class classification: CE loss
            loss = F.cross_entropy(logits, y)
            preds = torch.argmax(logits, dim=1)
            acc = (preds == y).float().mean()
            self.log("val/loss", loss, prog_bar=True)
            self.log("val/acc", acc, prog_bar=True)

        output = {"preds": preds, "targets": y}
        self.validation_step_outputs.append(output)
        return output

    def on_validation_epoch_end(self):
        # Aggregate all predictions
        all_preds = torch.cat([x["preds"] for x in self.validation_step_outputs]).cpu().numpy()
        all_targets = torch.cat([x["targets"] for x in self.validation_step_outputs]).cpu().numpy()

        if self.is_regression:
            # Regression metrics: MAE, MSE
            mae = np.mean(np.abs(all_preds - all_targets))
            mse = np.mean((all_preds - all_targets) ** 2)
            # Use negative MAE for monitoring (higher is better)
            self.log("val/balanced_acc", -mae, prog_bar=True)  # Keep same metric name for checkpoint
            self.log("val/mae_epoch", mae, prog_bar=True)
            self.log("val/mse_epoch", mse, prog_bar=False)
        else:
            # Classification metrics: Balanced accuracy
            balanced_acc = balanced_accuracy_score(all_targets, all_preds)
            self.log("val/balanced_acc", balanced_acc, prog_bar=True)

        # Clear outputs for next epoch
        self.validation_step_outputs.clear()

    def test_step(self, batch, batch_idx):
        x, y, _ = batch
        logits = self(x)

        if self.is_regression:
            preds = logits.squeeze(-1)
            probs = None
        elif self.is_binary_bce:
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).long()
        else:
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

        output = {"preds": preds, "targets": y, "probs": probs}
        self.test_step_outputs.append(output)
        return output

    def on_test_epoch_end(self):
        # Aggregate all predictions
        all_preds = torch.cat([x["preds"] for x in self.test_step_outputs]).cpu().numpy()
        all_targets = torch.cat([x["targets"] for x in self.test_step_outputs]).cpu().numpy()

        # Get probabilities (for AUC calculation)
        all_probs = None
        if self.test_step_outputs[0]["probs"] is not None:
            all_probs = torch.cat([x["probs"] for x in self.test_step_outputs]).cpu().numpy()

        if self.is_regression:
            # Regression metrics
            mae = np.mean(np.abs(all_preds - all_targets))
            mse = np.mean((all_preds - all_targets) ** 2)
            rmse = np.sqrt(mse)

            self.log("test/mae", mae)
            self.log("test/mse", mse)
            self.log("test/rmse", rmse)

            print(f"\nTest MAE: {mae:.4f}")
            print(f"Test MSE: {mse:.4f}")
            print(f"Test RMSE: {rmse:.4f}")
        else:
            # Classification metrics
            acc = accuracy_score(all_targets, all_preds)
            balanced_acc = balanced_accuracy_score(all_targets, all_preds)

            self.log("test/acc", acc)
            self.log("test/balanced_acc", balanced_acc)

            print(f"\n{'='*60}")
            print(f"Test Results")
            print(f"{'='*60}")
            print(f"Accuracy:          {acc:.4f}")
            print(f"Balanced Accuracy: {balanced_acc:.4f}")

            # Binary classification: add more metrics
            if self.is_binary_bce or len(np.unique(all_targets)) == 2:
                # AUC metrics (require probabilities)
                if all_probs is not None:
                    # For CrossEntropyLoss with 2 classes, use positive class (class 1) probability
                    if all_probs.ndim == 2 and all_probs.shape[1] == 2:
                        all_probs_binary = all_probs[:, 1]  # Use probability of class 1
                    else:
                        all_probs_binary = all_probs

                    auroc = roc_auc_score(all_targets, all_probs_binary)
                    auc_pr = average_precision_score(all_targets, all_probs_binary)

                    self.log("test/auroc", auroc)
                    self.log("test/auc_pr", auc_pr)

                    print(f"AUROC:             {auroc:.4f}")
                    print(f"AUC-PR:            {auc_pr:.4f}")

                # Precision, Recall, F1
                precision = precision_score(all_targets, all_preds, zero_division=0)
                recall = recall_score(all_targets, all_preds, zero_division=0)
                f1 = f1_score(all_targets, all_preds, zero_division=0)

                self.log("test/precision", precision)
                self.log("test/recall", recall)
                self.log("test/f1", f1)

                print(f"Precision:         {precision:.4f}")
                print(f"Recall (Sensitivity): {recall:.4f}")
                print(f"F1 Score:          {f1:.4f}")

                # Confusion matrix for specificity
                cm = confusion_matrix(all_targets, all_preds)
                if cm.shape == (2, 2):
                    tn, fp, fn, tp = cm.ravel()
                    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

                    self.log("test/specificity", specificity)
                    self.log("test/sensitivity", sensitivity)

                    print(f"Specificity:       {specificity:.4f}")
                    print(f"\nConfusion Matrix:")
                    print(f"  TN={tn}, FP={fp}")
                    print(f"  FN={fn}, TP={tp}")

            print(f"{'='*60}\n")

        # Clear outputs
        self.test_step_outputs.clear()

    def configure_optimizers(self):
        if self.multi_lr:
            # Use different learning rates for encoder and classifier
            # Following CBraMod original: classifier LR is higher
            encoder_params = list(self.encoder.parameters())
            classifier_params = list(self.classifier.parameters())

            optimizer = torch.optim.AdamW([
                {'params': encoder_params, 'lr': self.lr},
                {'params': classifier_params, 'lr': self.lr * self.lr_classifier_multiplier}
            ], weight_decay=self.weight_decay)

            print(f"Multi-LR enabled: encoder_lr={self.lr:.2e}, classifier_lr={self.lr * self.lr_classifier_multiplier:.2e}")
        else:
            # Use same learning rate for all parameters
            optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay
            )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs
        )

        return [optimizer], [scheduler]
