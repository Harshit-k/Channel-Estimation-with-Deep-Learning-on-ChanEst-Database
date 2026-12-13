import h5py
import numpy as np

file_path = "6G_ChanEst_Dataset_10k_Samples.h5"

with h5py.File(file_path, "r") as f:

    logs = f["logs"]

    columns = [
        "snrLog_dB",
        "delaySpreadLog_s",
        "dopplerLog_Hz",
        "speedLog_mps",
        "corrH11Log",
        "nmseH11Log",
        "seedLog"
    ]

    print("ANALYSE DES PARAMETRES")
    print("=" * 50)

    for name in columns:
        values = logs[name][:].flatten()

        print(f"\n{name}")
        print("Nombre de valeurs :", len(values))
        print("Minimum :", np.min(values))
        print("Maximum :", np.max(values))
        print("Moyenne :", np.mean(values))

    # Examiner les profils TDL
    profile = logs["profileLog"][:]

    print("\nPROFILE LOG")
    print("Dimensions :", profile.shape)
    print("Premières valeurs :")
    print(profile[:, :10])

    print("\nValeurs distinctes dans chaque ligne :")
    for i in range(profile.shape[0]):
        print(f"Ligne {i} :", np.unique(profile[i]))


from collections import Counter

with h5py.File(file_path, "r") as f:

    profile = f["logs/profileLog"][:]

    profiles = [
        bytes(profile[:, i]).decode("ascii")
        for i in range(profile.shape[1])
    ]

    counts = Counter(profiles)

    print("\nRépartition des profils TDL :")

    for name, count in sorted(counts.items()):
        print(name, ":", count, "échantillons")
import json

with h5py.File(file_path, "r") as f:

    for name in ["cfg_json", "datasetMeta_json"]:

        raw = f["meta"][name][:]

        content = raw.tobytes().decode("utf-8")

        data = json.loads(content)

        print("\n==========", name, "==========")
        print(json.dumps(data, indent=4))
