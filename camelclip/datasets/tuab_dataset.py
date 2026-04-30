
import os
import pickle
import torch
from torch.utils.data import Dataset
import numpy as np
import random


class TUABPatchDataset(Dataset):
    """
    TUAB  
     pickle  

    Supports dynamic train/val splitting:
    - Subject-level split (no subject in both train/val)
    - Stratified by pathological status (optional)
    - Reproducible with seed

    Examples:
        # Load test set
        >>> test_dataset = TUABPatchDataset(data_dir, split='eval')

        # Load train set with dynamic split
        >>> train_dataset = TUABPatchDataset(data_dir, split='train', mode='train', split_ratio=0.9)
        >>> val_dataset = TUABPatchDataset(data_dir, split='train', mode='val', split_ratio=0.9)
    """
    def __init__(self, data_dir, split='train', mode='train',
                 split_ratio=None, split_seed=None, stratified=None,
                 shuffle_files=True, shuffle_seed=None):
        """
        Args:
            data_dir: TUAB_PREPROCESSED_DIR
            split: Folder name ('train' or 'eval')
            mode: Split mode for dynamic splitting ('train', 'val', or 'all')
                  Only used when split='train'. When split='eval', mode is ignored.
            split_ratio: Train ratio for dynamic splitting (default: from config)
            split_seed: Seed for reproducible splitting (default: from config)
            stratified: Stratify by pathological status (default: from config)
            shuffle_files: Whether to shuffle file list (important for diversity)
            shuffle_seed: Seed for shuffling (if None, uses current random state)
        """
        # Import config defaults
        from config import TUAB_SPLIT_RATIO, TUAB_SPLIT_SEED, TUAB_STRATIFIED_SPLIT

        # Use config defaults if not provided
        if split_ratio is None:
            split_ratio = TUAB_SPLIT_RATIO
        if split_seed is None:
            split_seed = TUAB_SPLIT_SEED
        if stratified is None:
            stratified = TUAB_STRATIFIED_SPLIT

        self.split_dir = os.path.join(data_dir, split)

        # Load all files from the split directory
        all_files = sorted([
            os.path.join(self.split_dir, f)
            for f in os.listdir(self.split_dir)
            if f.endswith('.pkl')
        ])

        # Handle different split scenarios
        if split == 'eval':
            # Backward compatibility: eval is test set, use all files
            self.files = all_files
            print(f"Loaded {len(self.files)} {split} samples (test set)")

        elif split == 'train' and mode in ['train', 'val']:
            # Perform dynamic subject-level split
            from camelclip.utils.helpers import split_tuab_subjects

            train_files, val_files = split_tuab_subjects(
                all_files, split_ratio, split_seed, stratified
            )

            if mode == 'train':
                self.files = train_files
            else:  # mode == 'val'
                self.files = val_files

            print(f"Loaded {len(self.files)} {mode} samples "
                  f"(split_ratio={split_ratio:.2f}, stratified={stratified}, seed={split_seed})")

        elif split == 'train' and mode == 'all':
            # Use all training files without splitting
            self.files = all_files
            print(f"Loaded {len(self.files)} {split} samples (all files, no splitting)")

        else:
            raise ValueError(f"Invalid combination: split={split}, mode={mode}. "
                           f"Valid combinations: split='eval' (any mode), "
                           f"split='train' with mode='train'/'val'/'all'")

        # CRITICAL: Shuffle files to break patient clustering
        # Without this, same-patient samples cluster together in batches
        if shuffle_files:
            if shuffle_seed is not None:
                # Use explicit seed for reproducibility
                rng = np.random.RandomState(shuffle_seed)
                rng.shuffle(self.files)
            else:
                # Use global random state (already set by set_seed())
                np.random.shuffle(self.files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        """
        Returns:
            eeg_patches: (21, 6, 200)
            report: str
            sample_id: str
        """
        with open(self.files[idx], 'rb') as f:
            data = pickle.load(f)

        eeg_patches = data['eeg_patches']  # (21, 6, 200)
        report = data['report']  # str
        sample_id = data['sample_id']  # str

        return eeg_patches, report, sample_id

    @staticmethod
    def collate_fn(batch):
        """
        Collate function for DataLoader

        Returns:
            eeg_tensor: (B, 21, 6, 200)
            reports: list of B strings
            sample_ids: list of B strings
        """
        eeg_patches = np.array([item[0] for item in batch], dtype=np.float32)
        reports = [item[1] for item in batch]
        sample_ids = [item[2] for item in batch]

        eeg_tensor = torch.from_numpy(eeg_patches)

        return eeg_tensor, reports, sample_ids


class LabeledTUABDataset(Dataset):
    """
    TUAB   (Classification)
    Report  label  

    Supports multiple tasks:
    - pathological: binary classification (normal=0, abnormal=1)
    - age: regression (continuous value)
    - gender: binary classification (M=0, F=1)
    - under_50: binary classification (>=50=0, <50=1)
    - medication: binary classification (no anti-epileptic drugs=0, has anti-epileptic drugs=1)

    Supports dynamic train/val splitting (same as TUABPatchDataset)
    """
    def __init__(self, data_dir, split='train', mode='train', task_name='pathological',
                 split_ratio=None, split_seed=None, stratified=None,
                 shuffle_files=True, shuffle_seed=None):
        """
        Args:
            data_dir: TUAB_PREPROCESSED_DIR
            split: Folder name ('train' or 'eval')
            mode: Split mode for dynamic splitting ('train', 'val', or 'all')
                  Only used when split='train'. When split='eval', mode is ignored.
            task_name: 'pathological', 'age', 'gender', 'under_50', or 'medication'
            split_ratio: Train ratio for dynamic splitting (default: from config)
            split_seed: Seed for reproducible splitting (default: from config)
            stratified: Stratify by pathological status (default: from config)
            shuffle_files: Whether to shuffle file list
            shuffle_seed: Seed for shuffling (if None, uses current random state)
        """
        # Import config defaults
        from config import TUAB_SPLIT_RATIO, TUAB_SPLIT_SEED, TUAB_STRATIFIED_SPLIT

        # Use config defaults if not provided
        if split_ratio is None:
            split_ratio = TUAB_SPLIT_RATIO
        if split_seed is None:
            split_seed = TUAB_SPLIT_SEED
        if stratified is None:
            stratified = TUAB_STRATIFIED_SPLIT

        self.split_dir = os.path.join(data_dir, split)
        self.task_name = task_name

        # Load all files from the split directory
        all_files = sorted([
            os.path.join(self.split_dir, f)
            for f in os.listdir(self.split_dir)
            if f.endswith('.pkl')
        ])

        # Handle different split scenarios (same logic as TUABPatchDataset)
        if split == 'eval':
            # Backward compatibility: eval is test set, use all files
            self.files = all_files
            print(f"Loaded {len(self.files)} {split} samples (task={task_name}, test set)")

        elif split == 'train' and mode in ['train', 'val']:
            # Perform dynamic subject-level split
            from camelclip.utils.helpers import split_tuab_subjects

            train_files, val_files = split_tuab_subjects(
                all_files, split_ratio, split_seed, stratified
            )

            if mode == 'train':
                self.files = train_files
            else:  # mode == 'val'
                self.files = val_files

            print(f"Loaded {len(self.files)} {mode} samples (task={task_name}, "
                  f"split_ratio={split_ratio:.2f}, stratified={stratified}, seed={split_seed})")

        elif split == 'train' and mode == 'all':
            # Use all training files without splitting
            self.files = all_files
            print(f"Loaded {len(self.files)} {split} samples (task={task_name}, all files, no splitting)")

        else:
            raise ValueError(f"Invalid combination: split={split}, mode={mode}. "
                           f"Valid combinations: split='eval' (any mode), "
                           f"split='train' with mode='train'/'val'/'all'")

        # Shuffle files for diversity
        if shuffle_files:
            if shuffle_seed is not None:
                # Use explicit seed for reproducibility
                rng = np.random.RandomState(shuffle_seed)
                rng.shuffle(self.files)
            else:
                # Use global random state (already set by set_seed())
                np.random.shuffle(self.files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        """
        Returns:
            eeg_patches: (21, 6, 200)
            label: int or float (depends on task)
            sample_id: str
        """
        with open(self.files[idx], 'rb') as f:
            data = pickle.load(f)

        eeg_patches = data['eeg_patches']  # (21, 6, 200)
        report = data['report']  # str
        sample_id = data['sample_id']  # str

        # Parse report to extract metadata
        age, gender, pathological = self._parse_report(report)

        # Extract label based on task
        if self.task_name == 'pathological':
            # Binary classification: normal=0, abnormal=1
            label = 1 if pathological else 0
        elif self.task_name == 'age':
            # Regression: age as float
            label = float(age) if age is not None else 50.0  # default to 50 if missing
        elif self.task_name == 'gender':
            # Binary classification: M=0, F=1
            label = 0 if gender == 'M' else 1
        elif self.task_name == 'under_50':
            # Binary classification: >=50 years old=0, <50 years old=1
            age_val = age if age is not None else 50
            label = 1 if age_val < 50 else 0
        elif self.task_name == 'medication':
            # Binary classification: anti-epileptic drugs detection
            # Following EEGClip implementation
            medication_list = ["keppra", "dilantin", "depakote"]
            report_lower = report.lower()
            label = 1 if any(med in report_lower for med in medication_list) else 0
        else:
            raise ValueError(f"Unknown task_name: {self.task_name}")

        return eeg_patches, label, sample_id

    @staticmethod
    def _parse_report(report):
        """
        Parse report string to extract age, gender, and pathological status

        Args:
            report: str like "age: 39, gender: M, pathological: False, ..."

        Returns:
            age: int or None
            gender: str ('M' or 'F') or None
            pathological: bool or None
        """
        age = None
        gender = None
        pathological = None

        # Split by comma to get key-value pairs
        parts = report.split(',')

        for part in parts:
            part_lower = part.lower().strip()

            # Extract age
            if part_lower.startswith('age:'):
                try:
                    age = int(part.split(':')[1].strip())
                except:
                    pass

            # Extract gender
            elif part_lower.startswith('gender:'):
                gender = part.split(':')[1].strip()

            # Extract pathological
            elif part_lower.startswith('pathological:'):
                value = part.split(':')[1].strip().lower()
                pathological = (value == 'true')

        return age, gender, pathological

    @staticmethod
    def collate_fn(batch):
        """
        Collate function for DataLoader

        Returns:
            eeg_tensor: (B, 21, 6, 200)
            labels: (B,) tensor (int64 for classification, float32 for regression)
            sample_ids: list of B strings
        """
        eeg_patches = np.array([item[0] for item in batch], dtype=np.float32)
        labels = [item[1] for item in batch]
        sample_ids = [item[2] for item in batch]

        # Determine dtype based on label type
        # If labels are float, use float32 (regression)
        # If labels are int, use int64 (classification)
        if isinstance(labels[0], float):
            labels_array = np.array(labels, dtype=np.float32)
        else:
            labels_array = np.array(labels, dtype=np.int64)

        eeg_tensor = torch.from_numpy(eeg_patches)
        label_tensor = torch.from_numpy(labels_array)

        return eeg_tensor, label_tensor, sample_ids
