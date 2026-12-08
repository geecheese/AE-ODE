# data_generation/grayscott/gen_2d_grayscott.py
#
# Initial Gray-Scott 2D data generator for the existing AE-ROM pipeline.
# Output matches the current 2D code contract:
#   U: (T, 2, H, W)   where channel 0 = u, channel 1 = v
#   t: (T,)
# Optional extras: x, y, dx, dy, Du, Dv, F, k, dt, steps_per_snap
#
# PDE (periodic BC):
#   u_t = D_u * Lap(u) - u v^2 + F (1 - u)
#   v_t = D_v * Lap(v) + u v^2 - (F + k) v
#
# Design goals for v1:
#   1) robust and easy to run
#   2) produce smooth, clearly evolving 2-channel trajectories
#   3) keep exact shape compatibility with train_ae2d.py / train_latent_ode2d.py / eval_strict_2d.py
#
# Example:
#   python data_generation/grayscott/gen_2d_grayscott.py \
#       --H 64 --W 64 --T 400 \
#       --dt 1.0 --steps_per_snap 20 \
#       --Du 0.16 --Dv 0.08 --F 0.060 --k 0.062 \
#       --seed 0 \
#       --out artifacts_2d/data/grayscott_U_TCHW_T400.npz

import argparse
import os
import numpy as np


def laplacian_periodic(a: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """5-point Laplacian with periodic boundary conditions."""
    return (
        (np.roll(a, -1, axis=0) - 2.0 * a + np.roll(a, 1, axis=0)) / (dy * dy)
        + (np.roll(a, -1, axis=1) - 2.0 * a + np.roll(a, 1, axis=1)) / (dx * dx)
    )


def rhs_gray_scott(
    u: np.ndarray,
    v: np.ndarray,
    Du: float,
    Dv: float,
    F: float,
    k: float,
    dx: float,
    dy: float,
):
    """Return du/dt, dv/dt for Gray-Scott."""
    uvv = u * (v * v)
    lap_u = laplacian_periodic(u, dx=dx, dy=dy)
    lap_v = laplacian_periodic(v, dx=dx, dy=dy)

    du = Du * lap_u - uvv + F * (1.0 - u)
    dv = Dv * lap_v + uvv - (F + k) * v
    return du, dv


def rk4_step(
    u: np.ndarray,
    v: np.ndarray,
    dt: float,
    Du: float,
    Dv: float,
    F: float,
    k: float,
    dx: float,
    dy: float,
):
    k1u, k1v = rhs_gray_scott(u, v, Du, Dv, F, k, dx, dy)
    k2u, k2v = rhs_gray_scott(u + 0.5 * dt * k1u, v + 0.5 * dt * k1v, Du, Dv, F, k, dx, dy)
    k3u, k3v = rhs_gray_scott(u + 0.5 * dt * k2u, v + 0.5 * dt * k2v, Du, Dv, F, k, dx, dy)
    k4u, k4v = rhs_gray_scott(u + dt * k3u, v + dt * k3v, Du, Dv, F, k, dx, dy)

    un = u + (dt / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
    vn = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return un, vn


def make_initial_condition(
    H: int,
    W: int,
    seed: int = 0,
    square_frac: float = 0.12,
    u_noise: float = 0.01,
    v_noise: float = 0.01,
    n_spots: int = 3,
    spot_radius_frac: float = 0.04,
):
    """
    Standard Gray-Scott style IC:
    - background: u≈1, v≈0
    - central square perturbation
    - a few random circular seeds
    - tiny noise to break symmetry
    """
    rng = np.random.default_rng(seed)

    u = np.ones((H, W), dtype=np.float64)
    v = np.zeros((H, W), dtype=np.float64)

    # central square perturbation
    hh = max(2, int(round(square_frac * H)))
    ww = max(2, int(round(square_frac * W)))
    cy, cx = H // 2, W // 2
    y0, y1 = max(0, cy - hh), min(H, cy + hh)
    x0, x1 = max(0, cx - ww), min(W, cx + ww)
    u[y0:y1, x0:x1] = 0.50
    v[y0:y1, x0:x1] = 0.25

    # random circular seeds to make patterns less trivial in v1
    rr = max(1, int(round(spot_radius_frac * min(H, W))))
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(max(0, int(n_spots))):
        sy = int(rng.integers(rr, max(rr + 1, H - rr)))
        sx = int(rng.integers(rr, max(rr + 1, W - rr)))
        mask = (yy - sy) ** 2 + (xx - sx) ** 2 <= rr * rr
        u[mask] = 0.50
        v[mask] = 0.25

    # small noise
    u += u_noise * rng.standard_normal((H, W))
    v += v_noise * rng.standard_normal((H, W))

    # keep fields in a physically sensible range for initial state
    u = np.clip(u, 0.0, 1.2)
    v = np.clip(v, 0.0, 1.2)
    return u, v


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--W", type=int, default=64)
    ap.add_argument("--T", type=int, default=400, help="number of saved snapshots")
    ap.add_argument("--dt", type=float, default=1.0, help="internal RK4 time step")
    ap.add_argument("--steps_per_snap", type=int, default=20, help="RK4 steps between saved snapshots")

    # Gray-Scott parameters: a common pattern-forming regime
    ap.add_argument("--Du", type=float, default=0.16)
    ap.add_argument("--Dv", type=float, default=0.08)
    ap.add_argument("--F", type=float, default=0.060)
    ap.add_argument("--k", type=float, default=0.062)

    # grid spacing (default = unit lattice)
    ap.add_argument("--dx", type=float, default=1.0)
    ap.add_argument("--dy", type=float, default=1.0)

    # IC controls
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--square_frac", type=float, default=0.12)
    ap.add_argument("--u_noise", type=float, default=0.01)
    ap.add_argument("--v_noise", type=float, default=0.01)
    ap.add_argument("--n_spots", type=int, default=3)
    ap.add_argument("--spot_radius_frac", type=float, default=0.04)

    # robustness
    ap.add_argument("--clip_min", type=float, default=-0.05,
                    help="post-step safety clip lower bound")
    ap.add_argument("--clip_max", type=float, default=1.50,
                    help="post-step safety clip upper bound")
    ap.add_argument("--print_every", type=int, default=50,
                    help="print status every N snapshots")
    ap.add_argument("--out", default="artifacts_2d/data/grayscott_U_TCHW_T400.npz")
    return ap.parse_args()


def main():
    args = parse_args()

    H, W, T = int(args.H), int(args.W), int(args.T)
    dt = float(args.dt)
    sps = int(args.steps_per_snap)
    dx = float(args.dx)
    dy = float(args.dy)

    if H <= 0 or W <= 0 or T <= 1:
        raise ValueError("Need H>0, W>0, T>1.")
    if dt <= 0.0 or sps <= 0:
        raise ValueError("Need dt>0 and steps_per_snap>0.")
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("Need dx>0 and dy>0.")

    # simple coordinate arrays for consistency with your other generators
    x = (np.arange(W, dtype=np.float64) * dx).astype(np.float32)
    y = (np.arange(H, dtype=np.float64) * dy).astype(np.float32)

    u, v = make_initial_condition(
        H=H,
        W=W,
        seed=args.seed,
        square_frac=args.square_frac,
        u_noise=args.u_noise,
        v_noise=args.v_noise,
        n_spots=args.n_spots,
        spot_radius_frac=args.spot_radius_frac,
    )

    snaps = np.zeros((T, 2, H, W), dtype=np.float32)
    t_arr = np.zeros((T,), dtype=np.float32)

    sim_time = 0.0
    for k in range(T):
        snaps[k, 0] = u.astype(np.float32)
        snaps[k, 1] = v.astype(np.float32)
        t_arr[k] = np.float32(sim_time)

        if (k % max(1, args.print_every) == 0) or (k == T - 1):
            print(
                f"[GrayScott] snap {k:04d}/{T-1:04d} | t={sim_time:.2f} "
                f"| u[min,max]=({u.min():.4f},{u.max():.4f}) "
                f"| v[min,max]=({v.min():.4f},{v.max():.4f})"
            )

        for _ in range(sps):
            u, v = rk4_step(
                u, v, dt,
                Du=float(args.Du),
                Dv=float(args.Dv),
                F=float(args.F),
                k=float(args.k),
                dx=dx,
                dy=dy,
            )

            # Mild safety clip for v1 robustness.
            # This prevents rare explicit-step excursions from blowing up the whole run.
            u = np.clip(u, args.clip_min, args.clip_max)
            v = np.clip(v, args.clip_min, args.clip_max)

            if not (np.isfinite(u).all() and np.isfinite(v).all()):
                raise RuntimeError(
                    "NaN/Inf detected during Gray-Scott integration. "
                    "Try smaller dt, fewer steps_per_snap, or slightly different F/k."
                )
            sim_time += dt

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    np.savez(
        args.out,
        U=snaps,
        t=t_arr,
        x=x,
        y=y,
        dx=np.float32(dx),
        dy=np.float32(dy),
        Du=np.float32(args.Du),
        Dv=np.float32(args.Dv),
        F=np.float32(args.F),
        k=np.float32(args.k),
        dt=np.float32(dt),
        steps_per_snap=np.int32(sps),
        seed=np.int32(args.seed),
    )

    finite_ratio = float(np.isfinite(snaps).mean())
    print(f"✅ Saved: {args.out}")
    print(f"U shape: {snaps.shape} (T,2,H,W), finite_ratio={finite_ratio:.4f}")
    print(f"t shape: {t_arr.shape}, total_sim_time={float(t_arr[-1]):.2f}")
    print(
        f"Global ranges | u:[{float(snaps[:,0].min()):.4f}, {float(snaps[:,0].max()):.4f}] "
        f"v:[{float(snaps[:,1].min()):.4f}, {float(snaps[:,1].max()):.4f}]"
    )


if __name__ == "__main__":
    main()
