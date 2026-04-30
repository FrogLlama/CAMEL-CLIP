"""
Mumtaz Dataset Class (LMDB based)
Role: Load CBraMod LMDB database for classification training
MDD (Major Depressive Disorder) vs Normal binary classification
"""

import pickle
import torch
from torch.utils.data import Dataset
import numpy as np
import lmdb


class MumtazDataset(Dataset):
    """
    Mumtaz  (Classification, LMDB )
    MDD (Major Depressive Disorder)  
    """
    def __init__(self, data_dir, split='train', shuffle_files=True, shuffle_seed=None):
        """
        Args:
            data_dir: LMDB  
            split: 'train', 'val', or 'test'
            shuffle_files:    
            shuffle_seed:   (None global random state )
        """
        self.db = lmdb.open(data_dir, readonly=True, lock=False,
                           readahead=True, meminit=False)

        with self.db.begin(write=False) as txn:
            keys_dict = pickle.loads(txn.get('__keys__'.encode()))
            self.keys = keys_dict[split]

        if shuffle_files:
            if shuffle_seed is not None:
                rng = np.random.RandomState(shuffle_seed)
                rng.shuffle(self.keys)
            else:
                np.random.shuffle(self.keys)

        self.labels = []
        for key in self.keys:
            with self.db.begin(write=False) as txn:
                data = pickle.loads(txn.get(key.encode()))
                self.labels.append(data['label'])

        n_normal = sum(1 for l in self.labels if l == 0)
        n_mdd = sum(1 for l in self.labels if l == 1)

        print(f"Loaded {len(self.keys)} {split} samples from LMDB")
        print(f"  Normal: {n_normal}, MDD: {n_mdd}")
        print(f"  Class balance: {n_mdd / len(self.keys):.2%} MDD")

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        """
        Returns:
            eeg_patches: (19, 5, 200) - CBraMod  5 patches
            label: int (0: normal, 1: MDD)
            sample_id: str
        """
        key = self.keys[idx]
        with self.db.begin(write=False) as txn:
            data = pickle.loads(txn.get(key.encode()))

        eeg_patches = data['sample']  # (19, 5, 200)
        label = data['label']  # 0 or 1
        sample_id = key

        eeg_patches = eeg_patches * 1e6/30

        return eeg_patches, label, sample_id

    @staticmethod
    def collate_fn(batch):
        """
        Collate function for DataLoader

        Returns:
            eeg_tensor: (B, 19, 5, 200)
            labels: (B,)
            sample_ids: list of B strings
        """
        eeg_patches = np.array([item[0] for item in batch], dtype=np.float32)
        labels = np.array([item[1] for item in batch], dtype=np.int64)
        sample_ids = [item[2] for item in batch]

        eeg_tensor = torch.from_numpy(eeg_patches)
        label_tensor = torch.from_numpy(labels)

        return eeg_tensor, label_tensor, sample_ids

    def get_class_weights(self):
        """
            

        Returns:
            weights: (2,) tensor with class weights
        """
        n_samples = len(self.labels)
        n_classes = 2
        class_counts = np.bincount(self.labels, minlength=n_classes)

        # Inverse frequency weighting
        weights = n_samples / (n_classes * class_counts)
        return torch.FloatTensor(weights)

    def get_sample_weights(self):
        """
        WeightedRandomSampler    

        Returns:
            sample_weights: (N,) array with weight for each sample
        """
        class_weights = self.get_class_weights()
        sample_weights = np.array([class_weights[label].item() for label in self.labels])
        return sample_weights
