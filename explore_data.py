
import h5py

# Ouvrir le fichier HDF5
file_path = "6G_ChanEst_Dataset_10k_Samples.h5"

with h5py.File(file_path, "r") as f:

    print("Contenu du fichier HDF5 :")
    print(list(f.keys()))

    # Explorer chaque groupe
    def explore(name, obj):
        print("\nNom :", name)

        if isinstance(obj, h5py.Dataset):
            print("Type :", type(obj))
            print("Dimensions :", obj.shape)
            print("Type de données :", obj.dtype)

        elif isinstance(obj, h5py.Group):
            print("Groupe")

    f.visititems(explore)

with h5py.File("6G_ChanEst_Dataset_10k_Samples.h5", "r") as f:
    print("Variables dans logs :")
    print(list(f["logs"].keys()))
