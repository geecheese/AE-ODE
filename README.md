# AE-ODE

AE-ODE trains autoencoder-based latent Neural ODEs and analyzes how one-step discrepancies propagate during autonomous forecasts. The code includes the 1D and 2D autoencoders, the latent vector field, ten-substep RK4, the Latent-only, Physical-only and Joint objectives, and reference-Jacobian error decomposition.

## Install and check

Use Python 3.11 or 3.12. Install the dependencies in an isolated environment. For CUDA training, use a PyTorch build compatible with the local CUDA driver. The original experiments used PyTorch 2.5.1.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python experiments/scripts/run_boundary85.py smoke
```

The smoke check exercises all four model shapes, the fixed-step map, differentiation through the frozen physical decoder and ordered Jacobian products on CPU. It uses synthetic tensors and performs no optimizer updates.

## Data

The profiles live in `experiments/configs.json`. Paths below are relative to the repository root. Inputs must contain at least the first 100 uniformly spaced states, including the initialization at index 85. The code fits normalization and trains over indices 0–84, initializes once at index 85, and evaluates indices 86–99.

| Profile | Input file or download | Required field and time keys |
| --- | --- | --- |
| `1d_burgers` | [Download `burgers_shock.mat` from PINNs (Raissi et al.)](https://raw.githubusercontent.com/maziarraissi/PINNs/master/appendix/Data/burgers_shock.mat) | `usol` (space × time, 256 spatial points), `t` (time vector, nominal spacing 0.01). SHA-256: `f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf` |
| `2d_burgers` | `experiments/data/2d_burgers/burgers2d_U_TCHW.npz` | `U` (time × 2 × 32 × 32), `t` (nominal spacing 0.01) |
| `grayscott` | `experiments/data/grayscott/grayscott_U_TCHW_T400.npz` | `U` (time × 2 × 64 × 64), `t` (spacing 20) |
| `allencahn` | `experiments/data/allencahn/C.npz` | `field` (time × 128), `time` (spacing 0.04) |

The archived 2D Burgers, Gray–Scott, and Allen–Cahn reference files are included at the paths above. The Gray–Scott file contains all 400 saved states, and the loader uses the first 100. For 1D Burgers, click the download link above and pass the downloaded file to the training or evaluation command with `--data`. You can also use `--data` to select a different input for any profile. Trained weights and reference per-run errors are available in the pretrained weights release.

Data generation scripts are in `data_generation/burgers/`, `data_generation/grayscott/`, and `data_generation/allencahn/`. The published input files above can be used directly for training and evaluation.

## Pretrained weights

The [pretrained weights release](https://github.com/geecheese/AE-ODE/releases/tag/pretrained-weights-v1) contains the final revision's matched runs. Each archive includes one frozen AE and three latent ODEs per seed (`latent_only`, `physical_only`, and `joint`). The manifest lists model and input checksums, normalization, and the archived physical errors for each run.

| Profile | Download | Seeds |
| --- | --- | --- |
| `1d_burgers` | [Weights](https://github.com/geecheese/AE-ODE/releases/download/pretrained-weights-v1/1d_burgers-weights.tar.gz) | 0–7, 42, 123 |
| `2d_burgers` | [Weights](https://github.com/geecheese/AE-ODE/releases/download/pretrained-weights-v1/2d_burgers-weights.tar.gz) | 0–9 |
| `allencahn` | [Weights](https://github.com/geecheese/AE-ODE/releases/download/pretrained-weights-v1/allencahn-weights.tar.gz) | 0–9 |
| `grayscott` | [Weights](https://github.com/geecheese/AE-ODE/releases/download/pretrained-weights-v1/grayscott-weights.tar.gz) | 0–9 |

From the repository root after installing the dependencies, run this example to evaluate all three objectives for 2D Burgers, seed 0. The evaluator initializes at frame 85 and writes one NPZ per objective for frames 86–99. Reported relative L2 errors are fractions. CPU results can differ slightly from the archived CUDA evaluation.

```sh
case_id=2d_burgers
release=https://github.com/geecheese/AE-ODE/releases/download/pretrained-weights-v1
curl -fLO "$release/$case_id-weights.tar.gz"
curl -fLO "$release/SHA256SUMS"
awk -v file="$case_id-weights.tar.gz" '$2 == file' SHA256SUMS | sha256sum -c -
tar -xzf "$case_id-weights.tar.gz"
python experiments/scripts/run_boundary85.py evaluate --case "$case_id" \
  --models "weights/$case_id/seed0" --output "runs/$case_id-seed0-eval" --device cpu
```

To evaluate Allen–Cahn or Gray–Scott, set `case_id` to `allencahn` or `grayscott` and run the same block. For `1d_burgers`, also download the MAT file linked under [Data](#data) and append `--data burgers_shock.mat` to the evaluation command. Use a new output directory for each evaluation.

## Train and evaluate

The following commands train one matched seed on Allen–Cahn and write a separate 14-step forecast and Jacobian diagnostics for each objective. Use fresh output directories.

```sh
python experiments/scripts/run_boundary85.py train --case allencahn --seed 0 --output runs/allencahn-seed0
python experiments/scripts/run_boundary85.py evaluate --case allencahn --models runs/allencahn-seed0 --output runs/allencahn-seed0-eval --jacobian
```

Training uses the profile budgets and shares the AE, initial ODE weights and sampled starts across the three objectives. For a verified AE endpoint, pass its checkpoint with `--ae-checkpoint`. Both commands default to CUDA and accept `--device cpu`. Evaluation writes float32-mapped physical forecasts and relative L2 errors. With `--jacobian`, it also writes the float64 latent decomposition and a separate closure status. The archived Gray–Scott multiprecision adjudication is outside this entry point.

The standalone entry point combines the final experiment's numerical routines with portable data loading, checkpoint handling, and eager training. The original repository's batch-history checks, distributed scheduling, and frozen report generation require unpublished archives and are outside this release. In particular, the original 2D Burgers runs reused verified AE checkpoints. A fresh AE fit here creates a new run.
