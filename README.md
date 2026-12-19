# Channel Estimation with Deep Learning: CNN vs MLP

Course project for **Deep Learning at CentraleSupélec**. This repository implements and compares a Multi-Layer Perceptron (MLP) and a Convolutional Neural Network (CNN) for OFDM channel estimation using the [ChanEst dataset](https://data.mendeley.com/datasets/8w3zjj8hzc/1).

The project studies both in-distribution (ID) performance and generalisation to an out-of-distribution (OOD) test set containing higher-Doppler channel realisations. It also examines the effects of learning rate, batch size, network depth, width and dropout, and compares model accuracy with parameter count and inference latency.

## Project overview

The input to each model is the receiver-side LS channel estimate after 2-D linear interpolation. The target is the corresponding reference channel response on the OFDM resource grid. The models predict the full target channel tensor directly.

Two model implementations are provided:

- **MLP** — a dense, full-grid mapping.
- **CNN** — a convolutional model operating on the time-frequency channel representation.

The central hypothesis is that local time-frequency processing and convolutional weight sharing provide a useful inductive bias for channel estimation. The experiments test this hypothesis empirically; they do not assume that a CNN must outperform an MLP.

## Repository structure

| File | Description |
|---|---|
| `main.py` | Original/basic training and evaluation entry point for the MLP and CNN. |
| `cnn.py` | CNN architecture, training and evaluation routines. |
| `multiLayerPerceptron.py` | MLP architecture, training and evaluation routines. |
| `data_processing.py` | HDF5 loading and data-loader/split utilities used by `main.py`. |
| `run_experiments.py` | Controlled centre-point, OFAT and selected-interaction experiment runner. |
| `experiment_config.py` | Hyperparameter matrix, random seeds and training/timing settings. |
| `create_splits.py` | Creates the fixed Doppler-based train/validation/ID/OOD split. |
| `prepare_data.py` | Checks the split and computes the saved normalisation factor from training targets. |
| `baseline.py` | Evaluates the LS-plus-interpolation identity baseline. |
| `analyze_logs.py` | Analyses experiment logs. |
| `analyze_conditions.py` | Analyses performance across channel conditions. |
| `explore_data.py` | Basic dataset exploration. |
| `experiment1_design.md` | Experiment design notes. |
| `splits.npz` | Saved split indices used by the controlled experiment. |
| `scaling_factor.npy` | Saved global normalisation factor used by the experiment. |
| `requirements.txt` | Python dependencies. |

## Requirements and installation

Python 3.9 or later is recommended. Install the dependencies from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements include PyTorch, NumPy, h5py and Matplotlib. Install the PyTorch build appropriate for your operating system and accelerator if the default installation does not provide the desired CUDA or Apple MPS support. The scripts automatically select an available accelerator when `--device auto` is used by the experiment runner.

## Dataset setup

Download the ChanEst HDF5 dataset from:

<https://data.mendeley.com/datasets/8w3zjj8hzc/1>

Place the file in the repository root and use the expected filename:

```text
6G_ChanEst_Dataset_10k_Samples.h5
```

The HDF5 file is not included in this repository. If it is stored elsewhere, pass its directory to `run_experiments.py` with `--data-dir`, or pass its full path to `main.py` with `--data`.

The experiment runner also expects the following two files in the same data directory:

- `splits.npz` — fixed sample indices for train, validation, ID test and OOD test.
- `scaling_factor.npy` — the training-derived scalar used to scale both input and target tensors.

The repository includes the split and scaling files used for the reported experiments. Keep these files with the dataset when reproducing the results. Do not regenerate the scaling factor from validation or test data.

If you need to recreate the split and scaling files from the downloaded dataset, run:

```bash
python create_splits.py
python prepare_data.py
```

`create_splits.py` defines ID samples by Doppler frequency at or below **3751.3439557 Hz** and assigns samples above this threshold to the OOD test set. Within the ID subset, 70% is used for training, 15% for validation and 15% for ID testing. The OOD subset is held out for final evaluation. The split uses seed 42. `prepare_data.py` computes the scaling factor using the standard deviation of `Y_train` only, then applies the same factor to inputs and targets.

For the 10,000-sample dataset, the split used in the report is:

| Set | Samples | Share |
|---|---:|---:|
| Train | 5,250 | 52.5% |
| Validation | 1,125 | 11.25% |
| ID test | 1,125 | 11.25% |
| OOD test | 2,500 | 25.0% |
| **Total** | **10,000** | **100%** |

All sets are disjoint. The OOD evaluation specifically measures generalisation to higher-Doppler samples; it is not a test of every possible form of distribution shift.

## Running the code

There are two entry points.

### 1. Original/basic model run

`main.py` trains the MLP and CNN using the original training pipeline:

```bash
python main.py
```

Optional arguments include:

```bash
python main.py \
  --data "/path/to/6G_ChanEst_Dataset_10k_Samples.h5" \
  --batch-size 64 \
  --epochs 20 \
  --lr 0.001 \
  --seed 42
```

The MLP and CNN architecture settings can also be changed using `--mlp-layers`, `--mlp-hidden-size`, `--mlp-dropout`, `--cnn-layers`, `--cnn-filters` and `--cnn-dropout`.

### 2. Controlled experiment (used for the final report)

The controlled experiment is run with `run_experiments.py`. It uses the saved split and scaling files, evaluates a centre configuration, runs one-factor-at-a-time (OFAT) changes, and tests selected hyperparameter interactions.

First, run a short smoke test to check that the data and software environment are configured correctly:

```bash
python run_experiments.py --data-dir . --device auto --quick
```

The quick run is a software check only. **Do not use quick-run metrics as final experimental results.**

Run the complete experiment with:

```bash
python run_experiments.py --data-dir . --device auto
```

Optional controls:

```bash
# Explicitly select an accelerator
python run_experiments.py --data-dir . --device cuda
python run_experiments.py --data-dir . --device mps
python run_experiments.py --data-dir . --device cpu

# Change the epoch limit and early-stopping patience
python run_experiments.py \
  --data-dir . \
  --device auto \
  --max-epochs 40 \
  --patience 5
```

The full experiment can take several minutes or longer, particularly for the full-grid MLP. Run the smoke test first. Results are written to `experiment_results/` by default; use `--output-dir` to choose another location.

## Experimental design

The controlled experiment compares two architectures and five tunable hyperparameters:

1. Learning rate
2. Batch size
3. Number of layers
4. Width (hidden units for the MLP or filters for the CNN)
5. Dropout probability

The centre configuration is:

| Parameter | Centre value |
|---|---:|
| Learning rate | 0.001 |
| Batch size | 64 |
| Layers | 3 |
| Width | 32 |
| Dropout | 0.2 |
| Optimizer | Adam |
| Loss | MSE |
| Activation | ReLU |
| CNN kernel | 3 × 3 |

The experiment matrix is defined in `experiment_config.py`:

- **R00:** centre configuration, repeated with seeds 0, 1 and 2.
- **R01–R10:** OFAT experiments, changing one hyperparameter at a time relative to R00.
- **R11–R15:** selected interactions/corners, including capacity–dropout and learning-rate–batch-size combinations.

This gives 18 runs per architecture and 36 runs in total. The design is a screening study, not a full factorial experiment. OFAT results describe local effects around the centre configuration; they do not estimate all possible interactions.

### Protocol choices

To keep the comparison consistent and reproducible:

- Both architectures use the same train, validation, ID test and OOD test partitions.
- The fixed Doppler threshold is 3751.3439557 Hz. The runner does not substitute a different threshold.
- The saved global scaling factor is used for both X and Y. It is not recalculated using validation or test data.
- The models predict the full target directly; no residual-learning wrapper is added.
- The best checkpoint and best configuration are selected using validation NMSE only.
- ID and OOD test metrics are reserved for final evaluation and must not be used for model selection.
- Adam, MSE loss, ReLU, 3 × 3 CNN kernels, zero weight decay and FP32 are held fixed.
- The CNN uses `Dropout2d`, while the MLP uses element-wise dropout. This implementation difference should be considered when interpreting regularisation results.
- Parameter counts are reported as measured; the models are not parameter-matched.
- With a fixed epoch limit, changing batch size also changes the number of optimiser updates per epoch. Consider `epochs_run` and `training_seconds` when interpreting batch-size results.

## Evaluation metrics

The experiment records the following metrics:

1. **NMSE (dB):** global normalised mean-squared error. More negative values indicate better estimation accuracy.
2. **RMSE:** root mean squared error.
3. **MAE:** mean absolute error.
4. **R²:** coefficient of determination; values closer to one indicate a better fit.
5. **Worst-condition NMSE:** the maximum NMSE among SNR and Doppler tercile groups, omitting groups with fewer than 30 samples. Groups are evaluated separately for ID and OOD data.
6. **Inference latency:** median forward-pass time in milliseconds per sample at batch size one. Batch-128 throughput is also logged.

The experiment also records trainable parameter count, training duration, best epoch and per-epoch training/validation histories. The LS-plus-interpolation identity baseline is evaluated without neural-network refinement.

## Outputs

After a full run, `experiment_results/` contains:

| Output | Contents |
|---|---|
| `metrics.csv` | One row per architecture/configuration/seed, including validation, ID and OOD metrics, parameter count and timing. |
| `checkpoints/` | Best validation-NMSE checkpoint for each run. |
| `histories/` | Per-epoch training and validation logs in JSON format. |
| `centre_seed_summary.json` | Mean and standard deviation across the three R00 seeds. |
| `identity_baseline.json` | Metrics for the LS-plus-interpolation baseline. |
| `plots/` | Training curves, validation sensitivity, ID/OOD metric comparisons, NMSE versus SNR, and accuracy/latency/model-size plots. |

`analyze_logs.py` and `analyze_conditions.py` can be used for additional inspection of the saved experiment outputs.

## Results from the reported experiment

The following values are from the completed experiment and are included as a reference. They correspond to the best configuration for each architecture, selected using validation NMSE.

### Selected configurations

| Model | Run | Layers | Width | Dropout | Validation NMSE |
|---|---|---:|---:|---:|---:|
| MLP | R09 | 3 | 32 | 0.0 | -3.719 dB |
| CNN | R12 | 4 | 64 | 0.0 | -5.448 dB |

Both selected runs use learning rate 0.001 and batch size 64.

### Test-set comparison

| Set | Model | NMSE (dB) | RMSE | MAE | R² |
|---|---|---:|---:|---:|---:|
| ID | Identity baseline | -3.533 | 0.4711 | 0.3276 | 0.531 |
| ID | MLP | -3.557 | 0.4698 | 0.3455 | 0.533 |
| ID | CNN | **-5.527** | **0.3745** | **0.2673** | **0.703** |
| OOD | Identity baseline | -0.789 | 0.6234 | 0.4698 | 0.166 |
| OOD | MLP | -1.477 | 0.5759 | 0.4440 | 0.288 |
| OOD | CNN | **-2.143** | **0.5334** | **0.4035** | **0.389** |

The selected CNN has 113,154 trainable parameters and a batch-one median latency of approximately 0.611 ms/sample. The selected MLP has 1,115,984 parameters and a latency of approximately 0.205 ms/sample. Thus, the CNN uses about 9.9 times fewer parameters and achieves better test accuracy, but is about three times slower in the measured implementation.

The CNN's ID-to-OOD NMSE degradation is approximately 3.38 dB, compared with 2.08 dB for the MLP. The CNN is therefore more accurate in absolute terms on both test sets, but it does not have the smaller ID–OOD performance gap. These are results for this dataset, split, implementation and hardware; they should not be generalised to all channel distributions or deployment platforms.

The centre-point runs provide a basic indication of seed variability:

| Architecture | Validation NMSE (mean ± std) | ID NMSE mean | OOD NMSE mean |
|---|---:|---:|---:|
| MLP | -3.002 ± 0.024 dB | -2.819 dB | -1.114 dB |
| CNN | -5.063 ± 0.037 dB | -5.100 dB | -2.084 dB |

Only three seeds were used for this repeatability check, so these values are descriptive rather than a comprehensive statistical significance analysis.

## Interpretation and limitations

- Select the best configuration separately for each architecture using validation NMSE; report the ID/OOD metrics only after selection.
- Do not select a model based on OOD NMSE.
- Small differences between single-seed OFAT runs may reflect random variation. Use the three R00 seeds as a limited estimate of seed sensitivity.
- A low-learning-rate run that reaches the epoch limit may be under-trained.
- The OOD split changes Doppler by design. Conclusions concern high-Doppler distribution shift, not all forms of OOD generalisation.
- The dataset is synthetic. The results do not establish performance on real-world measured channels.
- The theoretical generalisation discussion motivates the CNN inductive-bias hypothesis, but does not prove that the CNN must win on this dataset. The cited bounds rely on assumptions such as bounded weights and structural constraints. The present CNN has no pooling, so observed gains should not be attributed to pooling.
- Latency depends on hardware, framework, batch size and implementation. Parameter count alone does not determine inference speed.

## Dataset reference

ChanEst dataset:

O. Okoyeigbo, X. Deng, R. Sheriff, D. Jeremiah, and O. Shobayo, “ChanEst Dataset: A Reconfigurable Framework and Benchmark for Deep Learning-Based 6G Channel Estimation,” *Telecom*, vol. 7, no. 3, Art. 65, 2026. https://doi.org/10.3390/telecom7030065

## Authors

Harshit Kale, Maycem and Safaa  
Deep Learning course project, CentraleSupélec — November 2026.
