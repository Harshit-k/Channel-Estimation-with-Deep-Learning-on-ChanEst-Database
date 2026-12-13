import h5py
import time
import numpy as np

# 1. Charger le dataset
with h5py.File("6G_ChanEst_Dataset_10k_Samples.h5", "r") as f:

    X = f["X_input"][:]
    Y = f["Y_label"][:]

    snr = f["logs/snrLog_dB"][:].flatten()
    doppler = f["logs/dopplerLog_Hz"][:].flatten()

# 2. Charger les indices des ensembles
splits = np.load("splits.npz")

id_idx = splits["id_test_idx"]
ood_idx = splits["ood_test_idx"]

# 3. Récupérer les données de test
X_id = X[id_idx]
Y_id = Y[id_idx]

X_ood = X[ood_idx]
Y_ood = Y[ood_idx]

# 4. Vérifier les dimensions
print("ID Test :", X_id.shape, Y_id.shape)
print("OOD Test :", X_ood.shape, Y_ood.shape)

print("SNR :", snr.shape)
print("Doppler :", doppler.shape)
def calculate_nmse(predictions, targets):
    error = np.sum((predictions - targets) ** 2)
    signal = np.sum(targets ** 2)

    nmse = error / signal
    nmse_db = 10 * np.log10(nmse)

    return nmse_db
# Calcul du NMSE de la baseline
nmse_id = calculate_nmse(X_id, Y_id)
nmse_ood = calculate_nmse(X_ood, Y_ood)

print("\n--- Baseline LS + interpolation ---")
print(f"NMSE ID Test  : {nmse_id:.4f} dB")
print(f"NMSE OOD Test : {nmse_ood:.4f} dB")
def calculate_rmse(predictions, targets):
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)

    return rmse
# Calcul de la RMSE
rmse_id = calculate_rmse(X_id, Y_id)
rmse_ood = calculate_rmse(X_ood, Y_ood)

print("\n--- RMSE ---")
print(f"RMSE ID Test  : {rmse_id:.6f}")
print(f"RMSE OOD Test : {rmse_ood:.6f}")
def calculate_mae(predictions, targets):
    mae = np.mean(np.abs(predictions - targets))
    return mae
# Calcul de la MAE
mae_id = calculate_mae(X_id, Y_id)
mae_ood = calculate_mae(X_ood, Y_ood)

print("\n--- MAE ---")
print(f"MAE ID Test  : {mae_id:.6f}")
print(f"MAE OOD Test : {mae_ood:.6f}")

# ==========================================
# 1. R²
# ==========================================

def calculate_r2(predictions, targets):
    error = np.sum((targets - predictions) ** 2)
    total_variation = np.sum((targets - np.mean(targets)) ** 2)

    return 1 - error / total_variation


# ==========================================
# 2. Worst-condition NMSE
# ==========================================

def calculate_worst_condition_nmse(predictions, targets, snr_values, doppler_values):

    results = {}

    # Trois groupes de SNR
    snr_bins = np.digitize(
        snr_values,
        np.quantile(snr_values, [1/3, 2/3])
    )

    for group in range(3):
        mask = snr_bins == group

        if np.any(mask):
            nmse = calculate_nmse(predictions[mask], targets[mask])
            results[f"SNR_group_{group+1}"] = nmse

    # Trois groupes de Doppler
    doppler_bins = np.digitize(
        doppler_values,
        np.quantile(doppler_values, [1/3, 2/3])
    )

    for group in range(3):
        mask = doppler_bins == group

        if np.any(mask):
            nmse = calculate_nmse(predictions[mask], targets[mask])
            results[f"Doppler_group_{group+1}"] = nmse

    # Le pire NMSE est le plus élevé en dB
    worst_group = max(results, key=results.get)
    worst_nmse = results[worst_group]

    return worst_nmse, worst_group, results


# ==========================================
# 3. Inference time de la baseline
# ==========================================

def calculate_inference_time(X, batch_size=64, repetitions=100):

    total_time = 0

    for _ in range(repetitions):
        start = time.perf_counter()

        for i in range(0, len(X), batch_size):
            batch = X[i:i + batch_size]

            # Baseline : utiliser directement X comme prédiction
            prediction = np.copy(batch)

        end = time.perf_counter()
        total_time += end - start

    # Temps moyen par échantillon, en millisecondes
    average_time = total_time / (repetitions * len(X)) * 1000

    return average_time

# ==========================================
# ÉVALUATION DES 3 MÉTRIQUES RESTANTES
# ==========================================

print("\n========== R² ==========")

r2_id = calculate_r2(X_id, Y_id)
r2_ood = calculate_r2(X_ood, Y_ood)

print(f"R² ID Test  : {r2_id:.6f}")
print(f"R² OOD Test : {r2_ood:.6f}")


# ==========================================
# WORST-CONDITION NMSE
# ==========================================

print("\n========== WORST-CONDITION NMSE ==========")

worst_id, group_id, details_id = calculate_worst_condition_nmse(
    X_id, Y_id, snr[id_idx], doppler[id_idx]
)

worst_ood, group_ood, details_ood = calculate_worst_condition_nmse(
    X_ood, Y_ood, snr[ood_idx], doppler[ood_idx]
)

print("\nID Test :")
for group, value in details_id.items():
    print(f"{group} : {value:.4f} dB")

print(f"Pire condition ID : {group_id} ({worst_id:.4f} dB)")

print("\nOOD Test :")
for group, value in details_ood.items():
    print(f"{group} : {value:.4f} dB")

print(f"Pire condition OOD : {group_ood} ({worst_ood:.4f} dB)")


# ==========================================
# INFERENCE TIME
# ==========================================

print("\n========== INFERENCE TIME ==========")

time_id = calculate_inference_time(X_id)
time_ood = calculate_inference_time(X_ood)

print(f"ID Test  : {time_id:.6f} ms/sample")
print(f"OOD Test : {time_ood:.6f} ms/sample")
