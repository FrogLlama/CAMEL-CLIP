# Zero-Shot Evaluation Callback for Channel-Aware CLIP

import torch
import torch.nn.functional as F
import numpy as np
from pytorch_lightning.callbacks import Callback
from sklearn.metrics import balanced_accuracy_score, accuracy_score, roc_auc_score
from typing import List, Dict, Optional

from config import TUAB_CHANNELS
from camelclip.utils.channel_text import generate_all_channel_infos, get_cached_descriptions

def load_synthetic_reports_safe(task_name: str, class_name: str, n_reports: int = 100) -> List[str]:
    """
    Safely load synthetic reports, returning empty list if not available.
    """
    try:
        from synthetic_reports.load_synthetic_reports import load_synthetic_reports
        reports = load_synthetic_reports(task_name, class_name)
        return reports[:n_reports]
    except Exception as e:
        print(f"Warning: Could not load synthetic reports for {task_name}/{class_name}: {e}")
        return []


class ZeroShotEvalCallback(Callback):
    """
    Zero-shot evaluation callback for Channel-Aware CLIP.

    Evaluates pathological classification on TUAB validation set.
    Uses synthetic reports for ensemble prototypes.
    """

    def __init__(
        self,
        val_dataset,
        eval_every_n_epochs: int = 1,
        num_samples: int = 1000,
        n_synthetic_reports: int = 100,
        device: str = 'cuda',
    ):
        super().__init__()
        self.val_dataset = val_dataset
        self.eval_every_n_epochs = eval_every_n_epochs
        self.num_samples = min(num_samples, len(val_dataset))
        self.n_synthetic_reports = n_synthetic_reports
        self.device = device
        self._descriptions = get_cached_descriptions()

        # Cache for class embeddings (computed once per epoch)
        self._class_embeddings_cache = None

    def _get_ensemble_class_embeddings(
        self,
        model,
        task_name: str = 'pathological'
    ) -> Dict[str, torch.Tensor]:
        """
        Create ensemble text embeddings using synthetic reports.

        For each class, load N synthetic reports, generate channel texts,
        encode them, and average to get the class prototype.
        """
        model.eval()

        # Task-specific class mappings
        task_classes = {
            'pathological': ['normal', 'abnormal'],
            'gender': ['male', 'female'],
            'under_50': ['under_50', 'over_50'],
        }

        class_names = task_classes.get(task_name, ['normal', 'abnormal'])
        class_embeddings = {}

        with torch.no_grad():
            for class_name in class_names:
                # Load synthetic reports
                reports = load_synthetic_reports_safe(
                    task_name, class_name, self.n_synthetic_reports
                )

                if not reports:
                    # Fallback to simple prompt if no reports available
                    if task_name == 'pathological':
                        report = f"pathological: {'True' if class_name == 'abnormal' else 'False'}"
                    elif task_name == 'gender':
                        report = f"gender: {'F' if class_name == 'female' else 'M'}"
                    else:
                        report = f"{task_name}: {class_name}"
                    reports = [report]

                # Generate channel texts and encode each report
                all_embeddings = []
                channel_infos = generate_all_channel_infos(
                    TUAB_CHANNELS, self._descriptions
                )
                for report in reports:
                    batch_texts = [channel_infos]  # (1, C)
                    text_emb = model.text_branch(batch_texts)  # (1, C×32)
                    all_embeddings.append(text_emb.squeeze(0))  # (C×32,)

                # Average all embeddings to get class prototype
                stacked = torch.stack(all_embeddings, dim=0)  # (N, C×32)
                prototype = stacked.mean(dim=0)  # (C×32,)
                prototype = F.normalize(prototype, dim=-1)

                class_embeddings[class_name] = prototype

        return class_embeddings

    def _extract_label_from_text(self, text: str) -> Optional[int]:
        """Extract pathological label from text."""
        if 'pathological: True' in text or 'pathological: true' in text.lower():
            return 1
        elif 'pathological: False' in text or 'pathological: false' in text.lower():
            return 0
        return None

    def on_validation_epoch_end(self, trainer, pl_module):
        """Run zero-shot evaluation at the end of validation epoch."""
        if trainer.current_epoch % self.eval_every_n_epochs != 0:
            return

        # Get ensemble class embeddings
        class_embeddings = self._get_ensemble_class_embeddings(pl_module, 'pathological')

        # Evaluate
        pl_module.eval()
        predictions = []
        labels = []
        scores = []

        # Random sample indices
        indices = np.random.choice(len(self.val_dataset), self.num_samples, replace=False)

        with torch.no_grad():
            for idx in indices:
                sample = self.val_dataset[idx]
                # Dataset returns: eeg, channel_texts, channel_names, sample_id, report
                eeg, channel_texts, channel_names, sample_id, report = sample

                # Extract label from first channel's text
                text = channel_texts[0] if isinstance(channel_texts, list) else channel_texts
                label = self._extract_label_from_text(text)
                if label is None:
                    continue

                # Encode EEG (wrap channel_names in list for batch dimension)
                eeg_tensor = torch.from_numpy(eeg).unsqueeze(0).to(self.device)
                eeg_emb = pl_module.eeg_branch(eeg_tensor, [channel_names])
                eeg_emb = eeg_emb.squeeze(0)

                # Compute similarities
                sim_abnormal = F.cosine_similarity(
                    eeg_emb.unsqueeze(0),
                    class_embeddings['abnormal'].unsqueeze(0)
                ).item()
                sim_normal = F.cosine_similarity(
                    eeg_emb.unsqueeze(0),
                    class_embeddings['normal'].unsqueeze(0)
                ).item()

                pred = 1 if sim_abnormal > sim_normal else 0
                score = sim_abnormal - sim_normal

                predictions.append(pred)
                labels.append(label)
                scores.append(score)

        if len(labels) == 0:
            return

        predictions = np.array(predictions)
        labels = np.array(labels)
        scores = np.array(scores)

        acc = accuracy_score(labels, predictions)
        bacc = balanced_accuracy_score(labels, predictions)

        try:
            auc = roc_auc_score(labels, scores)
        except:
            auc = 0.5

        pl_module.log('zeroshot/accuracy', acc, prog_bar=True)
        pl_module.log('zeroshot/balanced_accuracy', bacc, prog_bar=True)
        pl_module.log('zeroshot/auc', auc, prog_bar=False)

        print(f"\n[Zero-Shot Eval] Epoch {trainer.current_epoch}: "
              f"Acc={acc:.4f}, BAcc={bacc:.4f}, AUC={auc:.4f} "
              f"(n={len(labels)}, {self.n_synthetic_reports} reports/class)")


class ZeroShotEvalCallbackMultiTask(Callback):
    """
    Multi-task zero-shot evaluation callback using synthetic reports.

    Evaluates multiple tasks:
    - Pathological classification
    - Gender classification
    - Age group classification (under 50 vs 50+)
    """

    def __init__(
        self,
        val_dataset,
        eval_every_n_epochs: int = 1,
        num_samples: int = 1000,
        n_synthetic_reports: int = 100,
        device: str = 'cuda',
    ):
        super().__init__()
        self.val_dataset = val_dataset
        self.eval_every_n_epochs = eval_every_n_epochs
        self.num_samples = min(num_samples, len(val_dataset))
        self.n_synthetic_reports = n_synthetic_reports
        self.device = device
        self._descriptions = get_cached_descriptions()

        # Task definitions with synthetic report mappings
        self.tasks = {
            'pathological': {
                'classes': ['normal', 'abnormal'],  # class 0, class 1
                'extract_label': self._extract_pathological_label,
            },
            'gender': {
                'classes': ['male', 'female'],  # class 0, class 1
                'extract_label': self._extract_gender_label,
            },
            'under_50': {
                'classes': ['over_50', 'under_50'],  # class 0, class 1
                'extract_label': self._extract_age_label,
            },
        }

    def _extract_pathological_label(self, text: str) -> Optional[int]:
        if 'pathological: True' in text or 'pathological: true' in text.lower():
            return 1  # abnormal
        elif 'pathological: False' in text or 'pathological: false' in text.lower():
            return 0  # normal
        return None

    def _extract_gender_label(self, text: str) -> Optional[int]:
        if 'gender: F' in text:
            return 1  # female
        elif 'gender: M' in text:
            return 0  # male
        return None

    def _extract_age_label(self, text: str) -> Optional[int]:
        import re
        match = re.search(r'age: (\d+)', text)
        if match:
            age = int(match.group(1))
            return 1 if age < 50 else 0  # under_50=1, over_50=0
        return None

    def _get_ensemble_class_embeddings(
        self,
        model,
        task_name: str
    ) -> Dict[str, torch.Tensor]:
        """
        Create ensemble text embeddings using synthetic reports.
        """
        model.eval()
        task_info = self.tasks[task_name]
        class_names = task_info['classes']
        class_embeddings = {}

        with torch.no_grad():
            for class_name in class_names:
                # Load synthetic reports
                reports = load_synthetic_reports_safe(
                    task_name, class_name, self.n_synthetic_reports
                )

                if not reports:
                    # Fallback prompts
                    fallback_prompts = {
                        ('pathological', 'normal'): 'pathological: False',
                        ('pathological', 'abnormal'): 'pathological: True',
                        ('gender', 'male'): 'gender: M',
                        ('gender', 'female'): 'gender: F',
                        ('under_50', 'under_50'): 'age: 30',
                        ('under_50', 'over_50'): 'age: 60',
                    }
                    report = fallback_prompts.get((task_name, class_name), f"{task_name}: {class_name}")
                    reports = [report]

                # Generate channel texts and encode each report
                all_embeddings = []
                channel_infos = generate_all_channel_infos(
                    TUAB_CHANNELS, self._descriptions
                )
                for report in reports:
                    batch_texts = [channel_infos]
                    text_emb = model.text_branch(batch_texts)
                    all_embeddings.append(text_emb.squeeze(0))

                # Average to get class prototype
                stacked = torch.stack(all_embeddings, dim=0)
                prototype = stacked.mean(dim=0)
                prototype = F.normalize(prototype, dim=-1)

                class_embeddings[class_name] = prototype

        return class_embeddings

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch % self.eval_every_n_epochs != 0:
            return

        pl_module.eval()
        indices = np.random.choice(len(self.val_dataset), self.num_samples, replace=False)

        # Collect samples once
        samples_data = []
        with torch.no_grad():
            for idx in indices:
                sample = self.val_dataset[idx]
                # Dataset returns: eeg, channel_texts, channel_names, sample_id, report
                eeg, channel_texts, channel_names, sample_id, report = sample

                # Encode EEG (wrap channel_names in list for batch dimension)
                eeg_tensor = torch.from_numpy(eeg).unsqueeze(0).to(self.device)
                eeg_emb = pl_module.eeg_branch(eeg_tensor, [channel_names]).squeeze(0)

                text = channel_texts[0] if isinstance(channel_texts, list) else channel_texts

                samples_data.append({
                    'eeg_emb': eeg_emb,
                    'text': text,
                })

        # Evaluate each task
        results = {}
        for task_name, task_info in self.tasks.items():
            class_embeddings = self._get_ensemble_class_embeddings(pl_module, task_name)
            class_names = task_info['classes']

            predictions = []
            labels = []
            scores = []

            for sample in samples_data:
                label = task_info['extract_label'](sample['text'])
                if label is None:
                    continue

                # Compute similarities
                sims = []
                for class_name in class_names:
                    sim = F.cosine_similarity(
                        sample['eeg_emb'].unsqueeze(0),
                        class_embeddings[class_name].unsqueeze(0)
                    ).item()
                    sims.append(sim)

                # pred=1 if class_1 (index 1) has higher similarity
                pred = 1 if sims[1] > sims[0] else 0
                score = sims[1] - sims[0]

                predictions.append(pred)
                labels.append(label)
                scores.append(score)

            if len(labels) > 0:
                acc = accuracy_score(labels, predictions)
                bacc = balanced_accuracy_score(labels, predictions)

                try:
                    auc = roc_auc_score(labels, scores)
                except:
                    auc = 0.5

                pl_module.log(f'zeroshot/{task_name}_acc', acc)
                pl_module.log(f'zeroshot/{task_name}_bacc', bacc)
                pl_module.log(f'zeroshot/{task_name}_auc', auc)

                results[task_name] = {'acc': acc, 'bacc': bacc, 'auc': auc, 'n': len(labels)}

        # Calculate and log mean BACC across all tasks
        if results:
            mean_bacc = np.mean([m['bacc'] for m in results.values()])
            mean_acc = np.mean([m['acc'] for m in results.values()])
            pl_module.log('zeroshot/mean_bacc', mean_bacc, prog_bar=True)
            pl_module.log('zeroshot/mean_acc', mean_acc)

        # Print summary
        print(f"\n[Zero-Shot Eval] Epoch {trainer.current_epoch} ({self.n_synthetic_reports} reports/class):")
        for task_name, metrics in results.items():
            print(f"  {task_name}: Acc={metrics['acc']:.4f}, BAcc={metrics['bacc']:.4f}, "
                  f"AUC={metrics['auc']:.4f} (n={metrics['n']})")
        if results:
            print(f"  Mean BACC: {mean_bacc:.4f}")


class ZeroShotEvalCallbackSeparate(Callback):
    """
    Zero-shot evaluation callback for Separate Encoding CLIP model.

    Evaluates multiple tasks using separate report and channel info encoding.
    """

    def __init__(
        self,
        val_dataset,
        eval_every_n_epochs: int = 1,
        num_samples: int = 1000,
        n_synthetic_reports: int = 100,
        device: str = 'cuda',
    ):
        super().__init__()
        self.val_dataset = val_dataset
        self.eval_every_n_epochs = eval_every_n_epochs
        self.num_samples = min(num_samples, len(val_dataset))
        self.n_synthetic_reports = n_synthetic_reports
        self.device = device
        self._descriptions = get_cached_descriptions()

        # Import channel info utilities
        from camelclip.utils.channel_text import get_all_cached_channel_infos
        self._get_channel_infos = get_all_cached_channel_infos

        # Task definitions
        self.tasks = {
            'pathological': {
                'classes': ['normal', 'abnormal'],
                'extract_label': self._extract_pathological_label,
            },
            'gender': {
                'classes': ['male', 'female'],
                'extract_label': self._extract_gender_label,
            },
            'under_50': {
                'classes': ['over_50', 'under_50'],
                'extract_label': self._extract_age_label,
            },
        }

    def _extract_pathological_label(self, text: str) -> Optional[int]:
        if 'pathological: True' in text or 'pathological: true' in text.lower():
            return 1
        elif 'pathological: False' in text or 'pathological: false' in text.lower():
            return 0
        return None

    def _extract_gender_label(self, text: str) -> Optional[int]:
        if 'gender: F' in text:
            return 1
        elif 'gender: M' in text:
            return 0
        return None

    def _extract_age_label(self, text: str) -> Optional[int]:
        import re
        match = re.search(r'age: (\d+)', text)
        if match:
            age = int(match.group(1))
            return 1 if age < 50 else 0
        return None

    def _get_ensemble_class_embeddings(
        self,
        model,
        task_name: str,
        channel_infos: List[str]
    ) -> Dict[str, torch.Tensor]:
        """
        Create ensemble text embeddings using synthetic reports (Separate encoding).
        """
        model.eval()
        task_info = self.tasks[task_name]
        class_names = task_info['classes']
        class_embeddings = {}

        with torch.no_grad():
            for class_name in class_names:
                # Load synthetic reports
                reports = load_synthetic_reports_safe(
                    task_name, class_name, self.n_synthetic_reports
                )

                if not reports:
                    # Fallback prompts
                    fallback_prompts = {
                        ('pathological', 'normal'): 'pathological: False',
                        ('pathological', 'abnormal'): 'pathological: True',
                        ('gender', 'male'): 'gender: M',
                        ('gender', 'female'): 'gender: F',
                        ('under_50', 'under_50'): 'age: 30',
                        ('under_50', 'over_50'): 'age: 60',
                    }
                    report = fallback_prompts.get((task_name, class_name), f"{task_name}: {class_name}")
                    reports = [report]

                # Encode each report with channel infos
                all_embeddings = []
                for report in reports:
                    # Create batch with single sample
                    batch_reports = [report]
                    batch_channel_infos = [channel_infos]

                    text_emb = model.text_branch(batch_reports, batch_channel_infos)
                    all_embeddings.append(text_emb.squeeze(0))

                # Average to get class prototype
                stacked = torch.stack(all_embeddings, dim=0)
                prototype = stacked.mean(dim=0)
                prototype = F.normalize(prototype, dim=-1)

                class_embeddings[class_name] = prototype

        return class_embeddings

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch % self.eval_every_n_epochs != 0:
            return

        pl_module.eval()
        indices = np.random.choice(len(self.val_dataset), self.num_samples, replace=False)

        # Get channel infos (static, same for all samples)
        first_sample = self.val_dataset[0]
        channel_infos = first_sample[2]  # channel_infos
        channel_names = first_sample[3]  # channel_names

        # Collect samples once
        samples_data = []
        with torch.no_grad():
            for idx in indices:
                sample = self.val_dataset[idx]
                # Dataset returns: eeg, report, channel_infos, channel_names, sample_id
                eeg, report, _, _, sample_id = sample

                # Encode EEG
                eeg_tensor = torch.from_numpy(eeg).unsqueeze(0).to(self.device)
                eeg_emb = pl_module.eeg_branch(eeg_tensor, [channel_names]).squeeze(0)

                samples_data.append({
                    'eeg_emb': eeg_emb,
                    'report': report,
                })

        # Evaluate each task
        results = {}
        for task_name, task_info in self.tasks.items():
            class_embeddings = self._get_ensemble_class_embeddings(
                pl_module, task_name, channel_infos
            )
            class_names = task_info['classes']

            predictions = []
            labels = []
            scores = []

            for sample in samples_data:
                label = task_info['extract_label'](sample['report'])
                if label is None:
                    continue

                # Compute similarities
                sims = []
                for class_name in class_names:
                    sim = F.cosine_similarity(
                        sample['eeg_emb'].unsqueeze(0),
                        class_embeddings[class_name].unsqueeze(0)
                    ).item()
                    sims.append(sim)

                pred = 1 if sims[1] > sims[0] else 0
                score = sims[1] - sims[0]

                predictions.append(pred)
                labels.append(label)
                scores.append(score)

            if len(labels) > 0:
                acc = accuracy_score(labels, predictions)
                bacc = balanced_accuracy_score(labels, predictions)

                try:
                    auc = roc_auc_score(labels, scores)
                except:
                    auc = 0.5

                pl_module.log(f'zeroshot/{task_name}_acc', acc)
                pl_module.log(f'zeroshot/{task_name}_bacc', bacc)
                pl_module.log(f'zeroshot/{task_name}_auc', auc)

                results[task_name] = {'acc': acc, 'bacc': bacc, 'auc': auc, 'n': len(labels)}

        # Calculate and log mean BACC across all tasks
        if results:
            mean_bacc = np.mean([m['bacc'] for m in results.values()])
            mean_acc = np.mean([m['acc'] for m in results.values()])
            pl_module.log('zeroshot/mean_bacc', mean_bacc, prog_bar=True)
            pl_module.log('zeroshot/mean_acc', mean_acc)

        # Print summary
        print(f"\n[Zero-Shot Eval Separate] Epoch {trainer.current_epoch} ({self.n_synthetic_reports} reports/class):")
        for task_name, metrics in results.items():
            print(f"  {task_name}: Acc={metrics['acc']:.4f}, BAcc={metrics['bacc']:.4f}, "
                  f"AUC={metrics['auc']:.4f} (n={metrics['n']})")
        if results:
            print(f"  Mean BACC: {mean_bacc:.4f}")
