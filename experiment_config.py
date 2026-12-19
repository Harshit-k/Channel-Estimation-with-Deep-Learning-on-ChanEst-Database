"""
Experiment matrix for the ChanEst CNN-vs-MLP project.

The six proposal dimensions are:
  1. architecture: MLP / CNN (main comparison factor)
  2. learning rate
  3. batch size
  4. number of hidden/convolutional layers
  5. width (MLP neurons / CNN filters)
  6. dropout

Optimizer (Adam), loss (MSE), activation (ReLU), and CNN kernel size (3x3)
are held fixed to keep the experiment tractable and interpretable.
"""

from copy import deepcopy

CENTRE = {
    "lr": 1e-3,
    "batch_size": 64,
    "layers": 3,
    "width": 32,
    "dropout": 0.2,
}

def build_experiment_matrix():
    rows = []

    def add(run_id, label, **changes):
        cfg = deepcopy(CENTRE)
        cfg.update(changes)
        cfg.update({"run_id": run_id, "label": label})
        rows.append(cfg)

    add("R00", "Centre")
    add("R01", "High learning rate", lr=1e-2)
    add("R02", "Low learning rate", lr=1e-4)
    add("R03", "Small batch", batch_size=32)
    add("R04", "Large batch", batch_size=128)
    add("R05", "Shallow", layers=2)
    add("R06", "Deep", layers=4)
    add("R07", "Narrow", width=16)
    add("R08", "Wide", width=64)
    add("R09", "No dropout", dropout=0.0)
    add("R10", "Strong dropout", dropout=0.5)
    add("R11", "Lean", layers=2, width=16, dropout=0.0)
    add("R12", "Large, no regularisation", layers=4, width=64, dropout=0.0)
    add("R13", "Large, regularised", layers=4, width=64, dropout=0.5)
    add("R14", "High LR, large batch", lr=1e-2, batch_size=128)
    add("R15", "Low LR, small batch", lr=1e-4, batch_size=32)
    return rows

# Repeat only the centre point to estimate random-seed variability.
SEEDS_BY_RUN = {"R00": [0, 1, 2]}
DEFAULT_SEED = 0

MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 5
GRADIENT_CLIP_NORM = 1.0
WEIGHT_DECAY = 0.0

# Evaluation timing protocol.
TIMING_WARMUP = 20
TIMING_REPEATS = 200

# Metadata grouping for the proposal's worst-condition metric.
CONDITION_TERCILES = 3
MIN_GROUP_SIZE = 30
