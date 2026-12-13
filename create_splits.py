
import h5py
import numpy as np

# Fichiers et paramètres
file_path = "6G_ChanEst_Dataset_10k_Samples.h5"
threshold = 3751.3439556729572
seed = 42

# Lire les paramètres du dataset
with h5py.File(file_path, "r") as f:
    fd = f["logs/dopplerLog_Hz"][:].flatten()
    ds = f["logs/delaySpreadLog_s"][:].flatten() * 1e9  # ns
    snr = f["logs/snrLog_dB"][:].flatten()

N = len(fd)

# Séparer les indices ID et OOD
id_idx = np.where(fd <= threshold)[0]
ood_idx = np.where(fd > threshold)[0]

# Mélanger aléatoirement les indices ID
rng = np.random.default_rng(seed)
id_idx = rng.permutation(id_idx)

# Découper ID : 70% train, 15% validation, 15% ID test
n_train = int(0.70 * len(id_idx))
n_val = int(0.15 * len(id_idx))

train_idx = id_idx[:n_train]
val_idx = id_idx[n_train:n_train + n_val]
id_test_idx = id_idx[n_train + n_val:]

# Vérifier qu'il n'y a aucun chevauchement
all_idx = np.concatenate([
    train_idx, val_idx, id_test_idx, ood_idx
])

assert len(np.unique(all_idx)) == N, "Chevauchement entre les ensembles !"
assert np.array_equal(np.sort(all_idx), np.arange(N)), "Certains indices manquent !"

# Sauvegarder les indices
np.savez(
    "splits.npz",
    train_idx=train_idx,
    val_idx=val_idx,
    id_test_idx=id_test_idx,
    ood_test_idx=ood_idx,
    threshold=threshold,
    seed=seed
)

# Afficher les résultats
sets = {
    "Train": train_idx,
    "Validation": val_idx,
    "ID Test": id_test_idx,
    "OOD Test": ood_idx
}

print("RÉSULTATS DU DATASET SPLIT")
print("=" * 60)

for name, indices in sets.items():
    print(f"\n{name}: {len(indices)} samples")
    print(f"Doppler (Hz): {fd[indices].min():.2f} - {fd[indices].max():.2f}")
    print(f"Delay Spread (ns): {ds[indices].min():.2f} - {ds[indices].max():.2f}")
    print(f"SNR (dB): {snr[indices].min():.2f} - {snr[indices].max():.2f}")

print("\nTotal samples:", len(all_idx))
print("All sets are disjoint:", len(np.unique(all_idx)) == N)
print("File saved: splits.npz")
