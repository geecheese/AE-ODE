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

| Profile | Default input | Required field and time keys |
| --- | --- | --- |
| `1d_burgers` | `revision/data/1d_burgers/burgers_shock.mat` | `usol` (space × time, 256 spatial points), `t` (time vector, nominal spacing 0.01) |
| `2d_burgers` | `revision/data/2d_burgers/burgers2d_U_TCHW.npz` | `U` (time × 2 × 32 × 32), `t` (nominal spacing 0.01) |
| `grayscott` | `revision/data/grayscott/grayscott_U_TCHW_T400.npz` | `U` (time × 2 × 64 × 64), `t` (spacing 20) |
| `allencahn` | `revision/data/allencahn/C.npz` | `field` (time × 128), `time` (spacing 0.04) |

This repository supplies code and profiles. The archived PDE arrays, trained weights and frozen experiment outputs are separate inputs. The 1D Burgers MAT file must be obtained separately. The 2D Burgers and Gray–Scott generator scripts supply compatible inputs for new runs. Use the original archived files when reproducing the paper's numbers, since the exact historical generation command and initial-state arguments were not confirmed. Use `--data` to select an input outside the default locations.

```sh
python examples_2d/burgers/gen_2d_burgers.py --out revision/data/2d_burgers/burgers2d_U_TCHW.npz
python examples_2d/grayscott/gen_2d_grayscott.py --out revision/data/grayscott/grayscott_U_TCHW_T400.npz
python revision/scripts/generate_allencahn.py --output revision/data/allencahn/C.npz
```

## Train and evaluate

The following commands train one matched seed on Allen–Cahn and write a separate 14-step forecast and Jacobian diagnostics for each objective. Use fresh output directories.

```sh
python revision/scripts/run_boundary85.py train --case allencahn --seed 0 --output runs/allencahn-seed0
python revision/scripts/run_boundary85.py evaluate --case allencahn --models runs/allencahn-seed0 --output runs/allencahn-seed0-eval --jacobian
```

Training uses the profile budgets and shares the AE, initial ODE weights and sampled starts across the three objectives. For a verified AE endpoint, pass its checkpoint with `--ae-checkpoint`. Both commands default to CUDA and accept `--device cpu`. Evaluation writes float32-mapped physical forecasts and relative L2 errors. With `--jacobian`, it also writes the float64 latent decomposition and a separate closure status. A failed closure check is reported as a failure. The archived Gray–Scott multiprecision adjudication is outside this entry point.

The standalone entry point combines the final experiment's numerical routines with portable data loading, checkpoint handling, and eager training. The original repository's batch-history checks, distributed scheduling, and frozen report generation require unpublished archives and are outside this release. In particular, the original 2D Burgers runs reused verified AE checkpoints. A fresh AE fit here creates a new run.
