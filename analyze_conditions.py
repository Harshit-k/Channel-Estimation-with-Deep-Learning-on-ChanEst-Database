
import h5py
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

file_path = "6G_ChanEst_Dataset_10k_Samples.h5"

with h5py.File(file_path, "r") as f:

    # Recuperer les parametres
    fd = f["logs/dopplerLog_Hz"][:].flatten()
    ds = f["logs/delaySpreadLog_s"][:].flatten() * 1e9
    snr = f["logs/snrLog_dB"][:].flatten()

    # Recuperer les profils TDL
    profile = f["logs/profileLog"][:]
    profiles = [
        bytes(profile[:, i]).decode("ascii").strip()
        for i in range(profile.shape[1])
    ]

# 1. Histogramme du Doppler
plt.figure()
plt.hist(fd, bins=30)
plt.xlabel("Doppler (Hz)")
plt.ylabel("Nombre d'échantillons")
plt.title("Distribution du Doppler")
plt.savefig("hist_doppler.png")
plt.show()

# 2. Histogramme du Delay Spread
plt.figure()
plt.hist(ds, bins=30)
plt.xlabel("Delay Spread (ns)")
plt.ylabel("Nombre d'échantillons")
plt.title("Distribution du Delay Spread")
plt.savefig("hist_delay_spread.png")
plt.show()

# 3. Histogramme du SNR
plt.figure()
plt.hist(snr, bins=30)
plt.xlabel("SNR (dB)")
plt.ylabel("Nombre d'échantillons")
plt.title("Distribution du SNR")
plt.savefig("hist_snr.png")
plt.show()

# 4. Nombre d'échantillons par profil TDL
print("\nRépartition TDL :")
for name, count in sorted(Counter(profiles).items()):
    print(name, ":", count)

# 5. Calcul du seuil de Doppler (75e percentile)
threshold = np.percentile(fd, 75)

id_count = np.sum(fd <= threshold)
ood_count = np.sum(fd > threshold)

print("\nSeuil de Doppler :", threshold, "Hz")
print("Nombre ID :", id_count)
print("Nombre OOD :", ood_count)
print("\nRépartition TDL dans ID et OOD :")

for name in sorted(set(profiles)):
    id_count = sum(
        1 for i in range(len(fd))
        if profiles[i] == name and fd[i] <= threshold
    )

    ood_count = sum(
        1 for i in range(len(fd))
        if profiles[i] == name and fd[i] > threshold
    )

    print(f"{name} : ID = {id_count}, OOD = {ood_count}")