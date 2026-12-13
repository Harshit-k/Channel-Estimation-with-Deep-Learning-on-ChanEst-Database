
import h5py
import numpy as np

# Load the HDF5 dataset
file_path = "6G_ChanEst_Dataset_10k_Samples.h5"

with h5py.File(file_path, "r") as f:
    X = f["X_input"][:]
    Y = f["Y_label"][:]

# Load the saved splits
splits = np.load("splits.npz")

train_idx = splits["train_idx"]
val_idx = splits["val_idx"]
id_test_idx = splits["id_test_idx"]
ood_test_idx = splits["ood_test_idx"]

# Create the four subsets
X_train, Y_train = X[train_idx], Y[train_idx]
X_val, Y_val = X[val_idx], Y[val_idx]
X_id_test, Y_id_test = X[id_test_idx], Y[id_test_idx]
X_ood_test, Y_ood_test = X[ood_test_idx], Y[ood_test_idx]

# Display shapes
print("DATASET SHAPES")
print("=" * 40)

for name, data in [
    ("X_train", X_train),
    ("Y_train", Y_train),
    ("X_val", X_val),
    ("Y_val", Y_val),
    ("X_id_test", X_id_test),
    ("Y_id_test", Y_id_test),
    ("X_ood_test", X_ood_test),
    ("Y_ood_test", Y_ood_test)
]:
    print(f"{name}: {data.shape}")

# Calculate the scaling factor using Y_train only
scale = np.std(Y_train)

print("\nNORMALIZATION")
print("=" * 40)
print("Scaling factor:", scale)

# Apply the same scaling factor to X and Y
X_train_norm = X_train / scale
Y_train_norm = Y_train / scale

X_val_norm = X_val / scale
Y_val_norm = Y_val / scale

X_id_test_norm = X_id_test / scale
Y_id_test_norm = Y_id_test / scale

X_ood_test_norm = X_ood_test / scale
Y_ood_test_norm = Y_ood_test / scale

# Save the scaling factor
np.save("scaling_factor.npy", scale)

print("Scaling factor saved successfully.")

# Check normalized training data
print("Normalized Y_train std:", np.std(Y_train_norm))
