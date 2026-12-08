# AE-ODE

AE-ODE trains autoencoder-based latent Neural ODEs and analyzes how one-step discrepancies propagate during autonomous forecasts. The code includes the 1D and 2D autoencoders, the latent vector field, ten-substep RK4, the Latent-only, Physical-only and Joint objectives, and reference-Jacobian error decomposition.

## Install and check

Use Python 3.11 or 3.12. Install the dependencies in an isolated environment. For CUDA training, use a PyTorch build compatible with the local CUDA driver. The original experiments used PyTorch 2.5.1.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python revision/scripts/run_boundary85.py smoke
```

The smoke check exercises all four model shapes, the fixed-step map, differentiation through the frozen physical decoder and ordered Jacobian products on CPU. It uses synthetic tensors and performs no optimizer updates.

## Data

The profiles live in `revision/configs.json`. Paths below are relative to the repository root. Inputs must contain at least the first 100 uniformly spaced states, including the initialization at index 85. The code fits normalization and trains over indices 0–84, initializes once at index 85, and evaluates indices 86–99.

| Profile | Input file or download | Required field and time keys |
| --- | --- | --- |
| `1d_burgers` | [Download `burgers_shock.mat` from PINNs (Raissi et al.)](https://raw.githubusercontent.com/maziarraissi/PINNs/master/appendix/Data/burgers_shock.mat) | `usol` (space × time, 256 spatial points), `t` (time vector, nominal spacing 0.01). SHA-256: `f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf` |
| `2d_burgers` | `revision/data/2d_burgers/burgers2d_U_TCHW.npz` | `U` (time × 2 × 32 × 32), `t` (nominal spacing 0.01) |
| `grayscott` | `revision/data/grayscott/grayscott_U_TCHW_T400.npz` | `U` (time × 2 × 64 × 64), `t` (spacing 20) |
| `allencahn` | `revision/data/allencahn/C.npz` | `field` (time × 128), `time` (spacing 0.04) |

The archived 2D Burgers, Gray–Scott, and Allen–Cahn reference files are included at the paths above. The Gray–Scott file contains all 400 saved states, and the loader uses the first 100. For 1D Burgers, click the download link above and pass the downloaded file to the training or evaluation command with `--data`. You can also use `--data` to select a different input for any profile. Trained weights and frozen experiment outputs are separate inputs.

## Train and evaluate

The following commands train one matched seed on Allen–Cahn and write a separate 14-step forecast and Jacobian diagnostics for each objective. Use fresh output directories.

```sh
python revision/scripts/run_boundary85.py train --case allencahn --seed 0 --output runs/allencahn-seed0
python revision/scripts/run_boundary85.py evaluate --case allencahn --models runs/allencahn-seed0 --output runs/allencahn-seed0-eval --jacobian
```

Training uses the profile budgets and shares the AE, initial ODE weights and sampled starts across the three objectives. For a verified AE endpoint, pass its checkpoint with `--ae-checkpoint`. Both commands default to CUDA and accept `--device cpu`. Evaluation writes float32-mapped physical forecasts and relative L2 errors. With `--jacobian`, it also writes the float64 latent decomposition and a separate closure status. A failed closure check is reported as a failure. The archived Gray–Scott multiprecision adjudication is outside this entry point.

The standalone entry point combines the final experiment's numerical routines with portable data loading, checkpoint handling, and eager training. The original repository's batch-history checks, distributed scheduling, and frozen report generation require unpublished archives and are outside this release. In particular, the original 2D Burgers runs reused verified AE checkpoints. A fresh AE fit here creates a new run.
