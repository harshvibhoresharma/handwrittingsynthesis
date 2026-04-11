"""
PyTorch Dataset and DataLoader utilities for handwriting synthesis.

Wraps the existing preprocessed numpy arrays from ../data/processed/ into
a proper PyTorch Dataset with padding-aware batching.
"""

from __future__ import print_function
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class HandwritingDataset(Dataset):
    """
    PyTorch dataset for handwriting synthesis.

    Loads preprocessed numpy arrays:
        - x.npy: stroke sequences (N, MAX_STROKE_LEN, 3) — (dx, dy, eos)
        - x_len.npy: stroke lengths (N,)
        - c.npy: character sequences (N, MAX_CHAR_LEN)
        - c_len.npy: character lengths (N,)

    Each sample returns:
        - x: input strokes (stroke_len, 3)
        - y: target strokes (stroke_len, 3) — shifted by 1
        - x_len: actual stroke length (scalar)
        - c: character indices (char_len,)
        - c_len: actual character length (scalar)
    """

    def __init__(self, data_dir, indices=None):
        """
        Args:
            data_dir: Path to directory containing .npy files
            indices: Optional array of indices to use (for train/val split)
        """
        self.x = np.load(os.path.join(data_dir, 'x.npy'))
        self.x_len = np.load(os.path.join(data_dir, 'x_len.npy')).astype(np.int64)
        self.c = np.load(os.path.join(data_dir, 'c.npy')).astype(np.int64)
        self.c_len = np.load(os.path.join(data_dir, 'c_len.npy')).astype(np.int64)

        if indices is not None:
            self.x = self.x[indices]
            self.x_len = self.x_len[indices]
            self.c = self.c[indices]
            self.c_len = self.c_len[indices]

        print(f"Dataset loaded: {len(self)} samples")

    def __len__(self):
        return len(self.x_len)

    def __getitem__(self, idx):
        stroke_len = int(self.x_len[idx])

        # Input: strokes[0:stroke_len-1], Target: strokes[1:stroke_len]
        x = self.x[idx, :stroke_len - 1, :].astype(np.float32)
        y = self.x[idx, 1:stroke_len, :].astype(np.float32)
        x_len = stroke_len - 1

        c = self.c[idx, :int(self.c_len[idx])].astype(np.int64)
        c_len = int(self.c_len[idx])

        return {
            'x': torch.from_numpy(x),
            'y': torch.from_numpy(y),
            'x_len': x_len,
            'c': torch.from_numpy(c),
            'c_len': c_len,
        }


def collate_fn(batch):
    """
    Custom collate function that pads sequences to the max length in the batch.
    Much more memory-efficient than padding to global max length.
    """
    batch_size = len(batch)

    # Find max lengths in this batch
    max_x_len = max(item['x_len'] for item in batch)
    max_c_len = max(item['c_len'] for item in batch)

    # Allocate padded tensors
    x_padded = torch.zeros(batch_size, max_x_len, 3)
    y_padded = torch.zeros(batch_size, max_x_len, 3)
    c_padded = torch.zeros(batch_size, max_c_len, dtype=torch.long)
    x_lens = torch.zeros(batch_size, dtype=torch.long)
    c_lens = torch.zeros(batch_size, dtype=torch.long)

    for i, item in enumerate(batch):
        xl = item['x_len']
        cl = item['c_len']
        x_padded[i, :xl, :] = item['x']
        y_padded[i, :xl, :] = item['y']
        c_padded[i, :cl] = item['c']
        x_lens[i] = xl
        c_lens[i] = cl

    return {
        'x': x_padded,
        'y': y_padded,
        'x_len': x_lens,
        'c': c_padded,
        'c_len': c_lens,
    }


def create_data_loaders(
    data_dir,
    batch_size=32,
    val_batch_size=32,
    train_split=0.95,
    num_workers=0,
    seed=2018
):
    """
    Create train and validation DataLoaders.

    Args:
        data_dir: Path to directory containing preprocessed .npy files
        batch_size: Training batch size
        val_batch_size: Validation batch size
        train_split: Fraction of data for training
        num_workers: DataLoader workers
        seed: Random seed for reproducible splits

    Returns:
        train_loader, val_loader: PyTorch DataLoaders
    """
    # Load full dataset to get total count
    x_len = np.load(os.path.join(data_dir, 'x_len.npy'))
    n_total = len(x_len)

    # Create train/val split
    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_total)
    n_train = int(n_total * train_split)

    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    print(f"Total samples: {n_total}")
    print(f"Train samples: {len(train_indices)}")
    print(f"Val samples:   {len(val_indices)}")

    train_dataset = HandwritingDataset(data_dir, indices=train_indices)
    val_dataset = HandwritingDataset(data_dir, indices=val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader
