
# Data Preprocessing Module

import h5py
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset, Subset


class dataProcessor:
    def __init__(self, data_path, split_path=None, scale_path=None):
        self.data_path = Path(data_path)

        # Default paths: same folder as the HDF5 dataset
        self.split_path = (
            Path(split_path) if split_path is not None
            else self.data_path.parent / "splits.npz"
        )

        self.scale_path = (
            Path(scale_path) if scale_path is not None
            else self.data_path.parent / "scaling_factor.npy"
        )

    def extractData(self):
        with h5py.File(self.data_path, 'r') as f:
            required_keys = ('X_input', 'Y_label')
            missing_keys = [key for key in required_keys if key not in f]

            if missing_keys:
                raise KeyError(
                    f"Dataset is missing required HDF5 keys: {', '.join(missing_keys)}"
                )

            X = torch.from_numpy(f['X_input'][()]).float()
            Y = torch.from_numpy(f['Y_label'][()]).float()

        if X.shape != Y.shape:
            raise ValueError(
                f"Input and label shapes must match; "
                f"got {tuple(X.shape)} and {tuple(Y.shape)}"
            )

        if X.ndim != 4:
            raise ValueError(
                f"Expected data shaped [samples, channels, height, width]; "
                f"got {tuple(X.shape)}"
            )

        print(f"Loaded X_input and Y_label with shape {tuple(X.shape)}")
        return X, Y

    def splitData(self, X, Y, batch_size, seed=42):

        # Check that the split file exists.
        if not self.split_path.is_file():
            raise FileNotFoundError(
                f"Split file not found: {self.split_path}"
            )

        # Check that the saved scaling factor exists.
        if not self.scale_path.is_file():
            raise FileNotFoundError(
                f"Scaling factor file not found: {self.scale_path}"
            )

        # Load the existing indices. Do NOT create a new split.
        with np.load(self.split_path) as splits:
            required_keys = (
                "train_idx",
                "val_idx",
                "id_test_idx",
                "ood_test_idx"
            )

            missing_keys = [
                key for key in required_keys if key not in splits.files
            ]

            if missing_keys:
                raise KeyError(
                    f"Missing split keys: {', '.join(missing_keys)}"
                )

            train_idx = splits["train_idx"].copy()
            val_idx = splits["val_idx"].copy()
            id_test_idx = splits["id_test_idx"].copy()
            ood_test_idx = splits["ood_test_idx"].copy()

        # Load the existing scaling factor. Do NOT recalculate it.
        scale = float(np.load(self.scale_path))

        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid scaling factor: {scale}")

        # Check dataset compatibility.
        if len(X) != len(Y):
            raise ValueError("X and Y have different numbers of samples.")

        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero.")

        N = len(X)

        # Check that indices are valid.
        all_indices = np.concatenate([
            train_idx, val_idx, id_test_idx, ood_test_idx
        ])

        if np.any(all_indices < 0) or np.any(all_indices >= N):
            raise ValueError("Some split indices are outside the dataset.")

        if len(np.unique(all_indices)) != len(all_indices):
            raise ValueError("Overlap detected between the data splits.")

        if len(all_indices) != N:
            raise ValueError("Some samples are missing from the splits.")

        # Apply the previously calculated global scaling factor.
        # Both input and target are divided by the same factor.
        X = X / scale
        Y = Y / scale

        print(f"\nNormalization applied using saved scale: {scale:.8f}")
        print(f"Normalized Y_train std: {Y[train_idx].std().item():.7f}")

        # Create one dataset containing all normalized samples.
        dataset = TensorDataset(X, Y)

        # Use the existing indices to create four subsets.
        train_dataset = Subset(dataset, train_idx.tolist())
        val_dataset = Subset(dataset, val_idx.tolist())
        id_test_dataset = Subset(dataset, id_test_idx.tolist())
        ood_test_dataset = Subset(dataset, ood_test_idx.tolist())

        # Only training data is shuffled.
        generator = torch.Generator().manual_seed(seed)

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator
        )

        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )

        id_test_dataloader = DataLoader(
            id_test_dataset,
            batch_size=batch_size,
            shuffle=False
        )

        ood_test_dataloader = DataLoader(
            ood_test_dataset,
            batch_size=batch_size,
            shuffle=False
        )

        print("\nData split loaded successfully:")
        print(f"Train:      {len(train_dataset)} samples")
        print(f"Validation: {len(val_dataset)} samples")
        print(f"ID Test:    {len(id_test_dataset)} samples")
        print(f"OOD Test:   {len(ood_test_dataset)} samples")
        print(f"Total:      {N} samples")

        return (
            train_dataloader,
            val_dataloader,
            id_test_dataloader,
            ood_test_dataloader
        )
