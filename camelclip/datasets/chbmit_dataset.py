# CHB-MIT Dataset

import torch
from torch.utils.data import Dataset
import numpy as np
import os
import pickle
from scipy import signal
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
try:
    from config import DATA_ROOT
    CACHE_DIR = os.path.join(DATA_ROOT, "chbmit_cache")
except ImportError:
    CACHE_DIR = "./data_root/chbmit_cache"


def to_tensor(array):
    """Convert Numpy array to Torch tensor"""
    return torch.from_numpy(array).float()


class CHBMITDataset(Dataset):
    """
    CHB-MIT Dataset
    For seizure detection downstream task

    Disk caching: Save preprocessed data to {CACHE_DIR}/{split}_preprocessed.pkl
        -  :      (~1-2 )
        -  :    (~1)

    Memory caching: cache_in_memory=True (default)
        -     (train split ~34GB)
        -     ( <1ms)
    """
    def __init__(self, data_dir, split='train', cache_in_memory=True):
        """
        Args:
            data_dir: CHBMIT_DATA_DIR
            split: 'train', 'val', 'test'
            cache_in_memory: True     (: True)
        """
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        split_dir = os.path.join(data_dir, split)
        self.files = [
            os.path.join(split_dir, file)
            for file in sorted(os.listdir(split_dir))
            if file.endswith('.pkl')
        ]
        self.cache_in_memory = cache_in_memory
        self.cached_data = None
        self.cached_labels = None
        self.cached_sample_ids = None

        print(f"Found {len(self.files)} {split} samples from CHB-MIT")

        os.makedirs(CACHE_DIR, exist_ok=True)
        cache_file = os.path.join(CACHE_DIR, f"{split}_preprocessed.pkl")

        if os.path.exists(cache_file):
            print(f"Loading preprocessed data from disk cache: {cache_file}")
            self._load_from_disk(cache_file)
            print(f"✓ Loaded {len(self.files)} samples from disk cache")
        else:
            print(f"Disk cache not found. Preprocessing all data...")
            print(f"This will take 1-2 minutes but only needs to be done once.")
            self._preprocess_and_save(cache_file)
            print(f"✓ Preprocessed data saved to: {cache_file}")

    def _preprocess_and_save(self, cache_file):
        """    """
        n_samples = len(self.files)

        # Pre-allocate arrays
        all_data = np.zeros((n_samples, 16, 10, 200), dtype=np.float32)
        all_labels = np.zeros(n_samples, dtype=np.int64)
        all_sample_ids = []

        # Load and preprocess all files
        for idx, file in enumerate(tqdm(self.files, desc=f"Preprocessing {self.split} data")):
            data_dict = pickle.load(open(file, 'rb'))
            data = data_dict['X']  # (16, 2560)
            label = data_dict['y']

            # Resample to 2000 samples
            data = signal.resample(data, 2000, axis=1)

            # Reshape to patches (16, 10, 200)
            data = data.reshape(16, 10, 200)

            # Normalize
            data = data / 100.0

            # Store
            all_data[idx] = data.astype(np.float32)
            all_labels[idx] = label
            all_sample_ids.append(os.path.basename(file).replace('.pkl', ''))

        # Save to disk
        print(f"Saving preprocessed data to {cache_file}...")
        with open(cache_file, 'wb') as f:
            pickle.dump({
                'data': all_data,
                'labels': all_labels,
                'sample_ids': all_sample_ids,
            }, f, protocol=4)  # protocol=4 for better performance

        # Also keep in memory if cache_in_memory is True
        if self.cache_in_memory:
            self.cached_data = all_data
            self.cached_labels = all_labels
            self.cached_sample_ids = all_sample_ids

    def _load_from_disk(self, cache_file):
        """   """
        with open(cache_file, 'rb') as f:
            cache_dict = pickle.load(f)

        # Always load into memory (cache_in_memory is True by default)
        if self.cache_in_memory:
            self.cached_data = cache_dict['data']
            self.cached_labels = cache_dict['labels']
            self.cached_sample_ids = cache_dict['sample_ids']
        else:
            # If not caching in memory, store the cache_dict for later access
            self.disk_cache = cache_dict

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        """
        Returns:
            data: (16, 10, 200) patches
            label: int (0 or 1)
            sample_id: str
        """
        if self.cache_in_memory:
            return self.cached_data[idx], int(self.cached_labels[idx]), self.cached_sample_ids[idx]
        else:
            if hasattr(self, 'disk_cache'):
                return (
                    self.disk_cache['data'][idx],
                    int(self.disk_cache['labels'][idx]),
                    self.disk_cache['sample_ids'][idx]
                )
            else:
                file = self.files[idx]
                data_dict = pickle.load(open(file, 'rb'))
                data = data_dict['X']  # Raw data
                label = data_dict['y']

                # Resample to 2000 samples
                data = signal.resample(data, 2000, axis=1)

                # Reshape to patches (16, 10, 200)
                data = data.reshape(16, 10, 200)

                # Normalize
                data = data / 100.0

                # Sample ID from filename
                sample_id = os.path.basename(file).replace('.pkl', '')

                return data.astype(np.float32), label, sample_id

    @staticmethod
    def collate_fn(batch):
        """
        Collate function for DataLoader

        Returns:
            x_data: (B, 16, 10, 200)
            y_label: (B,)
            sample_ids: list of B strings
        """
        x_data = np.array([x[0] for x in batch])
        y_label = np.array([x[1] for x in batch])
        sample_ids = [x[2] for x in batch]
        return to_tensor(x_data), torch.from_numpy(y_label).long(), sample_ids
