"""Portable training and diagnostic entry point for the boundary-85 protocol."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import loadmat
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from latent_decomposition import compute, linear_noncommuting_test
from models import AE1D, AE2D, MLP, psi
from protocol import (METHODS, calibration, decoder_physical, losses, normalization,
                      optimizer, require, rollout, starts_for, step, target)

CONFIGS = json.loads((ROOT / "configs.json").read_text())


def input_data(case, source):
    if case["format"] == "mat":
        raw = loadmat(source)
        u, t = np.real(raw["usol"]).T, raw["t"].ravel()
        dt = float(np.median(np.diff(t)))
    else:
        with np.load(source, allow_pickle=False) as raw:
            if case["format"] == "allencahn":
                u = np.ascontiguousarray(raw["field"], dtype=np.float32)
                t = raw["time"]
            else:
                u, t = raw["U"], raw["t"]
        dt = float(t[1] - t[0])
    require(u.ndim == len(case["shape"]) + 1 and tuple(u.shape[1:]) == tuple(case["shape"])
            and len(u) == len(t) and len(t) >= 100, "Incorrect input shape or trajectory length")
    require(np.isfinite(u[:100]).all() and np.isfinite(t[:100]).all(), "Nonfinite input")
    require(np.isclose(dt, case["dt"], rtol=0, atol=1e-7)
            and np.allclose(np.diff(t[:100].astype(float)), dt, rtol=0, atol=1e-7),
            "Observation spacing does not match the profile")
    return u[:100].astype(np.float32), t[:100], dt


def autoencoder(case):
    shape = case["shape"]
    return AE1D(input_dim=shape[0], latent_dim=case["dim"]) if len(shape) == 1 else AE2D(
        *shape[1:], latent_dim=case["dim"], in_ch=shape[0])


def vector_field(case):
    return MLP(case["dim"], case["hidden"])


def save_weights(path, model):
    torch.save({"state_dict": model.state_dict()}, path)


def load_weights(path, model):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode(ae, u, mean, std):
    with torch.no_grad():
        return torch.cat([ae.encode(x) for x in ((u - mean) / std).split(1)])


def train_models(case, u, dt, seed, folder, device, ae_checkpoint):
    seed_all(seed)
    ae = autoencoder(case).to(device)
    mean, std = normalization(u)
    u, mean, std = (torch.as_tensor(x, device=device) for x in (u[:85], mean, std))
    normalized = (u - mean) / std
    epochs = case["ae_epochs"]
    if ae_checkpoint:
        load_weights(ae_checkpoint, ae)
    else:
        loader = torch.utils.data.DataLoader(normalized.cpu(), batch_size=case["ae_batch"], shuffle=True)
        for budget in epochs if isinstance(epochs, list) else [epochs]:
            opt = optimizer(ae)
            for _ in range(budget):
                batches = (normalized[p] for p in torch.randperm(85).split(32)) if isinstance(epochs, list) else loader
                for x in batches:
                    x = x.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.mse_loss(ae(x)[0], x)
                    loss.backward()
                    step(ae, opt)
    save_weights(folder / "ae.pt", ae)
    ae.eval().requires_grad_(False)
    latent = encode(ae, u, mean, std)
    seed_all(seed)
    initial = vector_field(case).to(device)
    save_weights(folder / "ode_initial.pt", initial)
    starts = starts_for(case, seed)
    np.save(folder / "starts.npy", starts)
    shared = (u, latent, mean, std)
    cal = calibration(initial, ae, shared, dt)
    (folder / "calibration.json").write_text(json.dumps(cal, indent=2) + "\n")
    for method in METHODS:
        model = copy.deepcopy(initial)
        opt = optimizer(model, case["weight_decay"])
        scheduler = torch.optim.lr_scheduler.StepLR(opt, 800, 0.5) if case["dim"] == 8 else None
        for indices in starts:
            opt.zero_grad(set_to_none=True)
            lz, lu = losses(model, ae, shared, torch.as_tensor(indices, device=device), dt, cal["eta"])
            target(lz, lu, cal["c"], method).backward()
            step(model, opt)
            if scheduler is not None:
                scheduler.step()
        save_weights(folder / f"{method}.pt", model)
        print(f"Saved {method} endpoint for seed {seed}", flush=True)


def norm(x):
    return np.linalg.norm(x.reshape(len(x), -1), axis=1)


def evaluate(case, u, time, dt, folder, output, device, diagnostics):
    ae = autoencoder(case).to(device).eval().requires_grad_(False)
    load_weights(folder / "ae.pt", ae)
    mean, std = (torch.as_tensor(x, device=device) for x in normalization(u))
    truth = u[85:100].astype(float)
    den = norm(truth)
    require((den > 4 * np.finfo(np.float32).eps * np.maximum(1., den)).all(), "Degenerate physical norm")
    z = encode(ae, torch.as_tensor(u[85:100], device=device), mean, std)
    output.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        rec = decoder_physical(ae, z, mean, std).cpu().numpy()
    for method in METHODS:
        field = vector_field(case).to(device).eval().requires_grad_(False)
        load_weights(folder / f"{method}.pt", field)
        pred = rollout(field, z[0], dt)
        with torch.no_grad():
            physical = decoder_physical(ae, pred, mean, std).cpu().numpy()
        err = norm(physical.astype(float) - truth) / den
        require(np.isfinite(err).all(), f"Nonfinite forecast: {method}")
        np.savez_compressed(output / f"{method}.npz", time=time[86:100], truth=truth[1:],
                            prediction=physical[1:], reconstruction=rec[1:], relative_l2=err[1:],
                            ae_relative_l2=(norm(rec.astype(float) - truth) / den)[1:])
        print(f"{method}: mean {err[1:].mean():.8g}; final {err[-1]:.8g}")
        if diagnostics:
            field64 = field.cpu().double()

            def mapping(state):
                return psi(state, field64, dt, 10)

            result = compute([mapping] * 14, z.cpu().double().numpy())
            valid = np.allclose(result["T"] + result["Xi"] + result["R"], result["epsilon"],
                                atol=1e-12, rtol=1e-10)
            np.savez_compressed(output / f"{method}_diagnostics.npz", **result, closure_valid=valid)
            print(f"{method}: float64 decomposition closure {'passed' if valid else 'failed'}")


def smoke():
    torch.manual_seed(0)
    for shape in ([256], [2, 32, 32], [2, 64, 64], [128]):
        dims = len(shape)
        case = {"shape": shape, "dim": 8 if dims == 1 else 16, "hidden": 64 if dims == 1 else 128}
        ae = autoencoder(case).eval().requires_grad_(False)
        field = vector_field(case)
        u = torch.randn(11, *shape)
        z = ae.encode(u)
        pred = rollout(field, z[0], 0.01)
        assert pred.shape == (15, case["dim"])
        lz, lu = losses(field, ae, (u, z, torch.tensor(0.), torch.tensor(1.)),
                        torch.tensor([0]), 0.01, 1e-12)
        target(lz, lu, 1., "joint").backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in field.parameters())
        assert all(p.grad is None for p in ae.parameters())
    assert linear_noncommuting_test()["passed"]
    print("CPU smoke checks passed for all four shapes and ordered Jacobian products")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke", help="Run local CPU checks without files or optimizer updates")
    for name in ("train", "evaluate"):
        p = commands.add_parser(name)
        p.add_argument("--case", required=True, choices=CONFIGS)
        p.add_argument("--data", type=Path, help="Override the profile's data path")
        p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
        p.add_argument("--output", type=Path, required=True, help="New output directory")
    commands.choices["train"].add_argument("--seed", type=int, required=True)
    commands.choices["train"].add_argument("--ae-checkpoint", type=Path)
    commands.choices["evaluate"].add_argument("--models", type=Path, required=True)
    commands.choices["evaluate"].add_argument("--jacobian", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "smoke":
        smoke()
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu for local checks")
    case = CONFIGS[args.case]
    u, time, dt = input_data(case, args.data or ROOT / case["data"])
    if args.command == "train":
        if args.seed not in case["seeds"]:
            parser.error("Seed is not in the selected profile")
        args.output.mkdir(parents=True, exist_ok=False)
        train_models(case, u, dt, args.seed, args.output, args.device, args.ae_checkpoint)
    else:
        evaluate(case, u, time, dt, args.models, args.output, args.device, args.jacobian)


if __name__ == "__main__":
    main()
