# Data Preprocessing Module
import h5py
from torch.utils.data import DataLoader, TensorDataset, random_split
import torch


class dataProcessor:
    def __init__(self, data_path):
        self.data_path = data_path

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
                f"Input and label shapes must match; got {tuple(X.shape)} and {tuple(Y.shape)}"
            )
        if X.ndim != 4:
            raise ValueError(
                f"Expected data shaped [samples, channels, height, width]; got {tuple(X.shape)}"
            )

        print(f"Loaded X_input and Y_label with shape {tuple(X.shape)}")
        return X, Y

    def splitData(self, X, Y, batch_size, seed=42):
        dataset = TensorDataset(X, Y)
        train_size = int(0.8 * len(dataset))
        test_size = len(dataset) - train_size

        generator = torch.Generator().manual_seed(seed)
        train_dataset, test_dataset = random_split(
            dataset, [train_size, test_size], generator=generator
        )

        train_dataloader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )
        test_dataloader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False
        )

        return train_dataloader, test_dataloader
  