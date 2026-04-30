# Channel-Aware TUAB Dataset

import os
import pickle
import random
import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Tuple, Optional, Dict

from config import TUAB_CHANNELS
from camelclip.utils.channel_text import (
    generate_all_channel_infos,
    get_cached_descriptions,
    get_all_cached_channel_infos,
)


class TUABPatchDatasetChannelAware(Dataset):
    """
    Channel-Aware TUAB Dataset.

    Extends TUABPatchDataset to support:
    - Per-channel text generation
    - Channel shuffling augmentation (at batch level in collate_fn)
    - Channel names output

    Returns:
        eeg_patches: (C, P, patch_size) numpy array
        channel_texts: List of C strings
        channel_names: List of C channel names
        sample_id: str
    """

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        mode: str = 'train',
        split_ratio: Optional[float] = None,
        split_seed: Optional[int] = None,
        stratified: Optional[bool] = None,
        shuffle_files: bool = True,
        shuffle_seed: Optional[int] = None,
        channel_shuffle: bool = False,
        channel_drop_prob: float = 0.0,
        channel_drop_max_ratio: float = 0.3,
        channel_names: Optional[List[str]] = None,
        # Legacy parameter for backward compatibility
        channel_shuffle_prob: float = 0.0,
    ):
        """
        Args:
            data_dir: TUAB_PREPROCESSED_DIR
            split: Folder name ('train' or 'eval')
            mode: Split mode ('train', 'val', or 'all')
            split_ratio: Train ratio for dynamic splitting
            split_seed: Seed for reproducible splitting
            stratified: Stratify by pathological status
            shuffle_files: Whether to shuffle file list
            shuffle_seed: Seed for shuffling
            channel_shuffle: Whether to enable channel shuffling (at batch level)
            channel_drop_prob: Probability of dropping channels (0.0 to 1.0)
            channel_drop_max_ratio: Maximum ratio of channels to drop (e.g., 0.3 = up to 30%)
            channel_names: List of channel names (default: TUAB_CHANNELS)
            channel_shuffle_prob: [DEPRECATED] Use channel_shuffle instead
        """
        from config import TUAB_SPLIT_RATIO, TUAB_SPLIT_SEED, TUAB_STRATIFIED_SPLIT

        # Use config defaults if not provided
        if split_ratio is None:
            split_ratio = TUAB_SPLIT_RATIO
        if split_seed is None:
            split_seed = TUAB_SPLIT_SEED
        if stratified is None:
            stratified = TUAB_STRATIFIED_SPLIT

        self.split_dir = os.path.join(data_dir, split)
        # Handle legacy parameter
        self.channel_shuffle = channel_shuffle or (channel_shuffle_prob > 0)
        self.channel_drop_prob = channel_drop_prob
        self.channel_drop_max_ratio = channel_drop_max_ratio
        self.channel_names = channel_names if channel_names else TUAB_CHANNELS

        # Load all files from the split directory
        all_files = sorted([
            os.path.join(self.split_dir, f)
            for f in os.listdir(self.split_dir)
            if f.endswith('.pkl')
        ])

        # Handle different split scenarios
        if split == 'eval':
            self.files = all_files
            print(f"Loaded {len(self.files)} {split} samples (channel-aware, test set)")

        elif split == 'train' and mode in ['train', 'val']:
            from camelclip.utils.helpers import split_tuab_subjects

            train_files, val_files = split_tuab_subjects(
                all_files, split_ratio, split_seed, stratified
            )

            if mode == 'train':
                self.files = train_files
            else:
                self.files = val_files

            print(f"Loaded {len(self.files)} {mode} samples (channel-aware, "
                  f"split_ratio={split_ratio:.2f}, shuffle={self.channel_shuffle}, "
                  f"drop_prob={channel_drop_prob})")

        elif split == 'train' and mode == 'all':
            self.files = all_files
            print(f"Loaded {len(self.files)} {split} samples (channel-aware, all files)")

        else:
            raise ValueError(f"Invalid combination: split={split}, mode={mode}")

        # Shuffle files
        if shuffle_files:
            if shuffle_seed is not None:
                rng = np.random.RandomState(shuffle_seed)
                rng.shuffle(self.files)
            else:
                np.random.shuffle(self.files)

        # Pre-load channel descriptions for efficiency
        self._descriptions = get_cached_descriptions()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, List[str], List[str], str, str]:
        """
        Returns:
            eeg_patches: (C, P, patch_size) numpy array
            channel_texts: List of C strings
            channel_names: List of C channel names
            sample_id: str
            report: str (for deterministic shuffling in collate_fn)
        """
        with open(self.files[idx], 'rb') as f:
            data = pickle.load(f)

        eeg_patches = data['eeg_patches']  # (C, P, patch_size)
        report = data['report']  # str
        sample_id = data['sample_id']  # str

        # Get channel names (copy to avoid modifying original)
        channel_names = list(self.channel_names)

        # Channel shuffling is handled at batch level in collate_fn
        # to ensure same report within a batch has same channel order

        # Generate per-channel texts (channel info only, report is separate)
        channel_texts = generate_all_channel_infos(
            channel_names, self._descriptions
        )

        return eeg_patches, channel_texts, channel_names, sample_id, report

    @staticmethod
    def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, List[List[str]], List[List[str]], List[str]]:
        """
        Standard collate function (no channel dropout, no shuffle).

        Returns:
            eeg_tensor: (B, C, P, patch_size) tensor
            channel_texts: List of B samples, each with C texts
            channel_names: List of B samples, each with C channel names
            sample_ids: List of B strings
        """
        num_channels = batch[0][0].shape[0]
        num_patches = batch[0][0].shape[1]
        patch_size = batch[0][0].shape[2]
        B = len(batch)

        eeg_array = np.zeros((B, num_channels, num_patches, patch_size), dtype=np.float32)
        for i, item in enumerate(batch):
            eeg_array[i] = item[0]

        eeg_tensor = torch.from_numpy(eeg_array)  # (B, C, P, S)

        # Collect channel texts (List[List[str]])
        channel_texts = [item[1] for item in batch]

        # Channel names
        channel_names = [item[2] for item in batch]

        # Sample IDs
        sample_ids = [item[3] for item in batch]

        return eeg_tensor, channel_texts, channel_names, sample_ids

    @staticmethod
    def make_collate_fn(
        channel_shuffle: bool = False,
        channel_drop_prob: float = 0.0,
        channel_drop_max_ratio: float = 0.3
    ):
        """
        Factory function to create a collate function with batch-level channel shuffle and dropout.

        Channel shuffle: Within a batch, samples with the same report get the same random channel order.
        Different batches will have different random orders even for the same report.

        Channel dropout: Same channels are dropped for all samples in a batch.

        Args:
            channel_shuffle: Whether to enable channel shuffling
            channel_drop_prob: Probability of applying channel dropout to a batch
            channel_drop_max_ratio: Maximum ratio of channels to drop

        Returns:
            Collate function
        """
        # Counter to ensure different randomness per batch call
        call_counter = [0]

        def collate_fn_with_augmentation(batch: List[Tuple]) -> Tuple[torch.Tensor, List[List[str]], List[List[str]], List[str]]:
            num_channels = batch[0][0].shape[0]
            num_patches = batch[0][0].shape[1]
            patch_size = batch[0][0].shape[2]
            B = len(batch)

            # Increment counter for batch-specific randomness
            call_counter[0] += 1
            batch_id = call_counter[0]

            # Generate shuffle permutations for each unique report in this batch
            # Same report within a batch -> same permutation
            # Different batch -> different permutation (even for same report)
            report_to_perm = {}
            if channel_shuffle:
                reports = [item[4] for item in batch]  # item[4] is report
                unique_reports = set(reports)
                for report in unique_reports:
                    # Use batch_id + report hash for batch-specific randomness
                    rng = random.Random(hash((batch_id, report)) & 0xFFFFFFFF)
                    perm = list(range(num_channels))
                    rng.shuffle(perm)
                    report_to_perm[report] = perm

            # Determine which channels to drop (batch-level decision)
            keep_indices = list(range(num_channels))
            if channel_drop_prob > 0:
                batch_seed = hash((tuple(item[3] for item in batch), batch_id)) & 0xFFFFFFFF
                rng = random.Random(batch_seed)

                if rng.random() < channel_drop_prob:
                    # Randomly drop some channels (same for entire batch)
                    max_drop = max(1, int(num_channels * channel_drop_max_ratio))
                    num_drop = rng.randint(1, max_drop)
                    drop_indices = set(rng.sample(range(num_channels), num_drop))
                    keep_indices = [i for i in range(num_channels) if i not in drop_indices]

            num_kept = len(keep_indices)

            # Build arrays
            eeg_array = np.zeros((B, num_kept, num_patches, patch_size), dtype=np.float32)
            all_channel_texts = []
            all_channel_names = []
            sample_ids = []

            for i, item in enumerate(batch):
                eeg_patches, channel_texts, channel_names, sample_id, report = item

                # Apply shuffle if enabled
                if channel_shuffle and report in report_to_perm:
                    perm = report_to_perm[report]
                    eeg_patches = eeg_patches[perm]
                    channel_texts = [channel_texts[j] for j in perm]
                    channel_names = [channel_names[j] for j in perm]

                # Apply dropout (select kept channels)
                eeg_array[i] = eeg_patches[keep_indices]
                all_channel_texts.append([channel_texts[j] for j in keep_indices])
                all_channel_names.append([channel_names[j] for j in keep_indices])
                sample_ids.append(sample_id)

            eeg_tensor = torch.from_numpy(eeg_array)  # (B, C', P, S)

            return eeg_tensor, all_channel_texts, all_channel_names, sample_ids

        return collate_fn_with_augmentation


class ChannelShuffleTransform:
    """
    Channel shuffling transform.
    Can be used as a separate transform if needed.
    """

    def __init__(self, shuffle_prob: float = 0.5):
        """
        Args:
            shuffle_prob: Probability of shuffling channels
        """
        self.shuffle_prob = shuffle_prob

    def __call__(
        self,
        eeg: np.ndarray,
        channel_texts: List[str],
        channel_names: List[str]
    ) -> Tuple[np.ndarray, List[str], List[str]]:
        """
        Apply channel shuffling.

        Args:
            eeg: (C, P, patch_size) array
            channel_texts: List of C strings
            channel_names: List of C channel names

        Returns:
            Shuffled (eeg, channel_texts, channel_names)
        """
        if random.random() < self.shuffle_prob:
            perm = list(range(len(channel_names)))
            random.shuffle(perm)

            eeg = eeg[perm]
            channel_texts = [channel_texts[i] for i in perm]
            channel_names = [channel_names[i] for i in perm]

        return eeg, channel_texts, channel_names


def create_channel_aware_dataloaders(
    data_dir: str,
    batch_size: int = 64,
    num_workers: int = 8,
    channel_shuffle_prob: float = 0.5,
    split_ratio: float = 0.9,
    split_seed: int = 42,
) -> Tuple:
    """
    Create train and validation dataloaders for channel-aware CLIP.

    Args:
        data_dir: TUAB_PREPROCESSED_DIR
        batch_size: Batch size
        num_workers: Number of workers for DataLoader
        channel_shuffle_prob: Channel shuffle probability for training
        split_ratio: Train/val split ratio
        split_seed: Seed for reproducible splitting

    Returns:
        train_loader, val_loader
    """
    from torch.utils.data import DataLoader

    # Training dataset (with channel shuffling)
    train_dataset = TUABPatchDatasetChannelAware(
        data_dir=data_dir,
        split='train',
        mode='train',
        split_ratio=split_ratio,
        split_seed=split_seed,
        channel_shuffle_prob=channel_shuffle_prob,
    )

    # Validation dataset (no shuffling)
    val_dataset = TUABPatchDatasetChannelAware(
        data_dir=data_dir,
        split='train',
        mode='val',
        split_ratio=split_ratio,
        split_seed=split_seed,
        channel_shuffle_prob=0.0,  # No shuffling for validation
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=TUABPatchDatasetChannelAware.collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle to get similar duplicate patterns as training
        num_workers=num_workers,
        collate_fn=TUABPatchDatasetChannelAware.collate_fn,
        pin_memory=True,
    )

    return train_loader, val_loader


class TUABPatchDatasetChannelAwareSeparate(Dataset):
    """
    Channel-Aware TUAB Dataset with Separate Report and Channel Info.

      (CBraModCLIPChannelAwareSeparate) .
    Report Channel Info  .
        collate_fn  .

    Returns:
        eeg_patches: (C, P, patch_size) numpy array
        report: str (Report)
        channel_infos: List of C strings (Channel Info, Report )
        channel_names: List of C channel names
        sample_id: str
    """

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        mode: str = 'train',
        split_ratio: Optional[float] = None,
        split_seed: Optional[int] = None,
        stratified: Optional[bool] = None,
        shuffle_files: bool = True,
        shuffle_seed: Optional[int] = None,
        channel_shuffle: bool = False,
        channel_names: Optional[List[str]] = None,
        # Legacy parameter
        channel_shuffle_prob: float = 0.0,
    ):
        """
        Args:
            data_dir: TUAB_PREPROCESSED_DIR
            split: Folder name ('train' or 'eval')
            mode: Split mode ('train', 'val', or 'all')
            split_ratio: Train ratio for dynamic splitting
            split_seed: Seed for reproducible splitting
            stratified: Stratify by pathological status
            shuffle_files: Whether to shuffle file list
            shuffle_seed: Seed for shuffling
            channel_shuffle: Whether to enable channel shuffling (at batch level)
            channel_names: List of channel names (default: TUAB_CHANNELS)
            channel_shuffle_prob: [DEPRECATED] Use channel_shuffle instead
        """
        from config import TUAB_SPLIT_RATIO, TUAB_SPLIT_SEED, TUAB_STRATIFIED_SPLIT

        if split_ratio is None:
            split_ratio = TUAB_SPLIT_RATIO
        if split_seed is None:
            split_seed = TUAB_SPLIT_SEED
        if stratified is None:
            stratified = TUAB_STRATIFIED_SPLIT

        self.split_dir = os.path.join(data_dir, split)
        # Handle legacy parameter
        self.channel_shuffle = channel_shuffle or (channel_shuffle_prob > 0)
        self.channel_names = channel_names if channel_names else TUAB_CHANNELS

        # Compute channel indices for filtering (if custom channel_names provided)
        self._channel_indices = None
        if channel_names is not None and channel_names != TUAB_CHANNELS:
            # Find indices of requested channels in the original TUAB_CHANNELS order
            self._channel_indices = []
            for ch in channel_names:
                if ch in TUAB_CHANNELS:
                    self._channel_indices.append(TUAB_CHANNELS.index(ch))
                else:
                    raise ValueError(f"Channel {ch} not found in TUAB_CHANNELS")
            print(f"  Channel filtering enabled: {len(self._channel_indices)}/{len(TUAB_CHANNELS)} channels")

        # Load all files
        all_files = sorted([
            os.path.join(self.split_dir, f)
            for f in os.listdir(self.split_dir)
            if f.endswith('.pkl')
        ])

        # Handle different split scenarios
        if split == 'eval':
            self.files = all_files
            print(f"Loaded {len(self.files)} {split} samples (separate encoding, test set)")

        elif split == 'train' and mode in ['train', 'val']:
            from camelclip.utils.helpers import split_tuab_subjects

            train_files, val_files = split_tuab_subjects(
                all_files, split_ratio, split_seed, stratified
            )

            if mode == 'train':
                self.files = train_files
            else:
                self.files = val_files

            print(f"Loaded {len(self.files)} {mode} samples (separate encoding, "
                  f"split_ratio={split_ratio:.2f}, shuffle={self.channel_shuffle})")

        elif split == 'train' and mode == 'all':
            self.files = all_files
            print(f"Loaded {len(self.files)} {split} samples (separate encoding, all files)")

        else:
            raise ValueError(f"Invalid combination: split={split}, mode={mode}")

        # Shuffle files
        if shuffle_files:
            if shuffle_seed is not None:
                rng = np.random.RandomState(shuffle_seed)
                rng.shuffle(self.files)
            else:
                np.random.shuffle(self.files)

        # Pre-load channel descriptions
        self._descriptions = get_cached_descriptions()

        # Pre-cache channel infos (static, so cache once)
        self._cached_channel_infos = get_all_cached_channel_infos(
            self.channel_names, self._descriptions
        )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, str, List[str], List[str], str]:
        """
        Returns:
            eeg_patches: (C, P, patch_size) numpy array
            report: str (Report)
            channel_infos: List of C strings (Channel Info)
            channel_names: List of C channel names
            sample_id: str
        """
        with open(self.files[idx], 'rb') as f:
            data = pickle.load(f)

        eeg_patches = data['eeg_patches']  # (C_full, P, patch_size)
        report = data['report']  # str
        sample_id = data['sample_id']  # str

        # Apply channel filtering if enabled
        if self._channel_indices is not None:
            eeg_patches = eeg_patches[self._channel_indices]  # (C_filtered, P, patch_size)

        # Get channel names (copy to avoid modifying original)
        channel_names = list(self.channel_names)
        channel_infos = list(self._cached_channel_infos)  # Use pre-cached

        # Channel shuffling is handled at batch level in collate_fn
        # to ensure same report within a batch has same channel order

        return eeg_patches, report, channel_infos, channel_names, sample_id

    @staticmethod
    def collate_fn(batch: List[Tuple]) -> Tuple[torch.Tensor, List[str], List[List[str]], List[List[str]], List[str]]:
        """
        Standard collate function for separate encoding (no shuffle).

        Returns:
            eeg_tensor: (B, C, P, patch_size) tensor
            reports: List of B report strings
            channel_infos: List of B samples, each with C channel info strings
            channel_names: List of B samples, each with C channel names
            sample_ids: List of B strings
        """
        num_channels = batch[0][0].shape[0]
        num_patches = batch[0][0].shape[1]
        patch_size = batch[0][0].shape[2]
        B = len(batch)

        eeg_array = np.zeros((B, num_channels, num_patches, patch_size), dtype=np.float32)
        for i, item in enumerate(batch):
            eeg_array[i] = item[0]

        eeg_tensor = torch.from_numpy(eeg_array)

        reports = [item[1] for item in batch]
        channel_infos = [item[2] for item in batch]
        channel_names = [item[3] for item in batch]
        sample_ids = [item[4] for item in batch]

        return eeg_tensor, reports, channel_infos, channel_names, sample_ids

    @staticmethod
    def make_collate_fn(
        channel_shuffle: bool = False,
        channel_drop_prob: float = 0.0,
        channel_drop_max_ratio: float = 0.3
    ):
        """
        Factory function to create a collate function with batch-level channel shuffle and dropout.

        Channel shuffle: Within a batch, samples with the same report get the same random channel order.
        Different batches will have different random orders even for the same report.

        Channel dropout: Same channels are dropped for all samples in a batch.

        Args:
            channel_shuffle: Whether to enable channel shuffling
            channel_drop_prob: Probability of applying channel dropout to a batch
            channel_drop_max_ratio: Maximum ratio of channels to drop

        Returns:
            Collate function
        """
        # Counter to ensure different randomness per batch call
        call_counter = [0]

        def collate_fn_with_augmentation(batch: List[Tuple]) -> Tuple[torch.Tensor, List[str], List[List[str]], List[List[str]], List[str]]:
            num_channels = batch[0][0].shape[0]
            num_patches = batch[0][0].shape[1]
            patch_size = batch[0][0].shape[2]
            B = len(batch)

            # Increment counter for batch-specific randomness
            call_counter[0] += 1
            batch_id = call_counter[0]

            # Generate shuffle permutations for each unique report in this batch
            report_to_perm = {}
            if channel_shuffle:
                reports = [item[1] for item in batch]  # item[1] is report
                unique_reports = set(reports)
                for report in unique_reports:
                    # Use batch_id + report hash for batch-specific randomness
                    rng = random.Random(hash((batch_id, report)) & 0xFFFFFFFF)
                    perm = list(range(num_channels))
                    rng.shuffle(perm)
                    report_to_perm[report] = perm

            # Determine which channels to drop (batch-level decision)
            keep_indices = list(range(num_channels))
            if channel_drop_prob > 0:
                batch_seed = hash((tuple(item[4] for item in batch), batch_id)) & 0xFFFFFFFF
                rng = random.Random(batch_seed)

                if rng.random() < channel_drop_prob:
                    # Randomly drop some channels (same for entire batch)
                    max_drop = max(1, int(num_channels * channel_drop_max_ratio))
                    num_drop = rng.randint(1, max_drop)
                    drop_indices = set(rng.sample(range(num_channels), num_drop))
                    keep_indices = [i for i in range(num_channels) if i not in drop_indices]

            num_kept = len(keep_indices)

            # Build arrays
            eeg_array = np.zeros((B, num_kept, num_patches, patch_size), dtype=np.float32)
            all_reports = []
            all_channel_infos = []
            all_channel_names = []
            sample_ids = []

            for i, item in enumerate(batch):
                eeg_patches, report, channel_infos, channel_names, sample_id = item

                # Apply shuffle if enabled
                if channel_shuffle and report in report_to_perm:
                    perm = report_to_perm[report]
                    eeg_patches = eeg_patches[perm]
                    channel_infos = [channel_infos[j] for j in perm]
                    channel_names = [channel_names[j] for j in perm]

                # Apply dropout (select kept channels)
                eeg_array[i] = eeg_patches[keep_indices]
                all_reports.append(report)
                all_channel_infos.append([channel_infos[j] for j in keep_indices])
                all_channel_names.append([channel_names[j] for j in keep_indices])
                sample_ids.append(sample_id)

            eeg_tensor = torch.from_numpy(eeg_array)

            return eeg_tensor, all_reports, all_channel_infos, all_channel_names, sample_ids

        return collate_fn_with_augmentation


def create_channel_aware_separate_dataloaders(
    data_dir: str,
    batch_size: int = 64,
    num_workers: int = 8,
    channel_shuffle_prob: float = 0.5,
    split_ratio: float = 0.9,
    split_seed: int = 42,
) -> Tuple:
    """
    Create train and validation dataloaders for separate encoding CLIP.

    Args:
        data_dir: TUAB_PREPROCESSED_DIR
        batch_size: Batch size
        num_workers: Number of workers for DataLoader
        channel_shuffle_prob: Channel shuffle probability for training
        split_ratio: Train/val split ratio
        split_seed: Seed for reproducible splitting

    Returns:
        train_loader, val_loader
    """
    from torch.utils.data import DataLoader

    # Training dataset
    train_dataset = TUABPatchDatasetChannelAwareSeparate(
        data_dir=data_dir,
        split='train',
        mode='train',
        split_ratio=split_ratio,
        split_seed=split_seed,
        channel_shuffle_prob=channel_shuffle_prob,
    )

    # Validation dataset
    val_dataset = TUABPatchDatasetChannelAwareSeparate(
        data_dir=data_dir,
        split='train',
        mode='val',
        split_ratio=split_ratio,
        split_seed=split_seed,
        channel_shuffle_prob=0.0,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=TUABPatchDatasetChannelAwareSeparate.collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=TUABPatchDatasetChannelAwareSeparate.collate_fn,
        pin_memory=True,
    )

    return train_loader, val_loader


if __name__ == '__main__':
    print("Testing Channel-Aware TUAB Dataset...")

    from config import TUAB_PREPROCESSED_DIR

    # Create dataset
    dataset = TUABPatchDatasetChannelAware(
        data_dir=TUAB_PREPROCESSED_DIR,
        split='train',
        mode='train',
        channel_shuffle_prob=0.5,
    )

    print(f"\nDataset size: {len(dataset)}")

    # Test single sample (now returns 5 elements including report)
    eeg, texts, names, sample_id, report = dataset[0]
    print(f"\nSample 0:")
    print(f"  EEG shape: {eeg.shape}")
    print(f"  Num channel texts: {len(texts)}")
    print(f"  Num channel names: {len(names)}")
    print(f"  Sample ID: {sample_id}")
    print(f"\n  First channel name: {names[0]}")
    print(f"  First channel text (truncated):")
    print(f"    {texts[0][:200]}...")

    # Test collate function (standard, no dropout)
    print("\n=== Testing Collate Function (no dropout) ===")
    batch = [dataset[i] for i in range(4)]
    eeg_tensor, channel_texts, channel_names, sample_ids = TUABPatchDatasetChannelAware.collate_fn(batch)

    print(f"Batch EEG shape: {eeg_tensor.shape}")
    print(f"Num samples in channel_texts: {len(channel_texts)}")
    print(f"Num texts per sample: {len(channel_texts[0])}")
    print(f"Channel names: {channel_names[:3]}...")

    # Test collate function with dropout
    print("\n=== Testing Collate Function (with dropout) ===")
    dropout_collate_fn = TUABPatchDatasetChannelAware.make_collate_fn(
        channel_drop_prob=1.0,  # Always drop for testing
        channel_drop_max_ratio=0.3,
    )
    eeg_tensor, channel_texts, channel_names, sample_ids = dropout_collate_fn(batch)
    print(f"Batch EEG shape (with dropout): {eeg_tensor.shape}")
    print(f"Num channels after dropout: {len(channel_texts[0])}")

    # Test DataLoader
    print("\n=== Testing DataLoader ===")
    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        collate_fn=TUABPatchDatasetChannelAware.collate_fn,
    )

    for batch in loader:
        eeg_tensor, channel_texts, channel_names, sample_ids = batch
        print(f"Batch shape: {eeg_tensor.shape}")
        print(f"Channel texts shape: {len(channel_texts)} x {len(channel_texts[0])}")
        break

    print("\n✅ Original dataset tests passed!")

    # Test Separate encoding dataset
    print("\n" + "="*60)
    print("Testing Separate Encoding Dataset...")
    print("="*60)

    dataset_sep = TUABPatchDatasetChannelAwareSeparate(
        data_dir=TUAB_PREPROCESSED_DIR,
        split='train',
        mode='train',
        channel_shuffle_prob=0.5,
    )

    print(f"\nSeparate Dataset size: {len(dataset_sep)}")

    # Test single sample
    eeg, report, channel_infos, names, sample_id = dataset_sep[0]
    print(f"\nSample 0:")
    print(f"  EEG shape: {eeg.shape}")
    print(f"  Report (truncated): {report[:100]}...")
    print(f"  Num channel infos: {len(channel_infos)}")
    print(f"  Num channel names: {len(names)}")
    print(f"  Sample ID: {sample_id}")
    print(f"\n  First channel name: {names[0]}")
    print(f"  First channel info (truncated):")
    print(f"    {channel_infos[0][:200]}...")

    # Test collate function
    print("\n=== Testing Separate Collate Function ===")
    batch = [dataset_sep[i] for i in range(4)]
    eeg_tensor, reports, channel_infos_batch, channel_names, sample_ids = \
        TUABPatchDatasetChannelAwareSeparate.collate_fn(batch)

    print(f"Batch EEG shape: {eeg_tensor.shape}")
    print(f"Num reports: {len(reports)}")
    print(f"Num samples in channel_infos: {len(channel_infos_batch)}")
    print(f"Num channel infos per sample: {len(channel_infos_batch[0])}")

    # Test DataLoader
    print("\n=== Testing Separate DataLoader ===")
    loader_sep = DataLoader(
        dataset_sep,
        batch_size=8,
        shuffle=True,
        num_workers=0,
        collate_fn=TUABPatchDatasetChannelAwareSeparate.collate_fn,
    )

    for batch in loader_sep:
        eeg_tensor, reports, channel_infos, channel_names, sample_ids = batch
        print(f"Batch shape: {eeg_tensor.shape}")
        print(f"Reports: {len(reports)}")
        print(f"Channel infos shape: {len(channel_infos)} x {len(channel_infos[0])}")
        break

    print("\n✅ All tests passed!")
