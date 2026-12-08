# data_generation/burgers/gen_2d_burgers.py
# Stable 2D viscous Burgers generator (periodic) with pseudo-spectral derivatives + 2/3 dealias + RK4.
# Output: .npz with U (T,2,H,W), x, y, t
#
# Example:
#   python data_generation/burgers/gen_2d_burgers.py --H 32 --W 32 --T 100 --nu 0.05 --dt 0.002 --steps_per_snap 5 \
#       --out artifacts_2d/burgers2d_U_TCHW.npz

import argparse
import os
import numpy as np

def make_wavenumbers(H, W, Lx=2*np.pi, Ly=2*np.pi):
    # angular wavenumbers for FFT derivatives
    kx_1d = 2*np.pi * np.fft.fftfreq(W, d=Lx/W)
    ky_1d = 2*np.pi * np.fft.fftfreq(H, d=Ly/H)
    kx, ky = np.meshgrid(kx_1d, ky_1d, indexing="xy")  # (H,W)
    return kx, ky

def make_dealias_mask(H, W):
    # 2/3 rule in index space: keep modes |k| <= N/3
    kx = np.fft.fftfreq(W) * W
    ky = np.fft.fftfreq(H) * H
    KX, KY = np.meshgrid(kx, ky, indexing="xy")
    kx_cut = W // 3
    ky_cut = H // 3
    mask = (np.abs(KX) <= kx_cut) & (np.abs(KY) <= ky_cut)
    return mask.astype(np.float32)

def fft_derivs(u: np.ndarray, kx: np.ndarray, ky: np.ndarray):
    uh = np.fft.fft2(u)
    ux = np.fft.ifft2(1j * kx * uh).real
    uy = np.fft.ifft2(1j * ky * uh).real
    lap = np.fft.ifft2(-(kx**2 + ky**2) * uh).real
    return ux, uy, lap

def dealias(q: np.ndarray, mask: np.ndarray):
    qh = np.fft.fft2(q)
    qh *= mask
    return np.fft.ifft2(qh).real

def rhs(u: np.ndarray, v: np.ndarray, nu: float, kx: np.ndarray, ky: np.ndarray, mask: np.ndarray):
    # 2D viscous Burgers (periodic) with dealiased nonlinear terms
    ux, uy, lapu = fft_derivs(u, kx, ky)
    vx, vy, lapv = fft_derivs(v, kx, ky)

    # Nonlinear advection terms (dealiased)
    adv_u = dealias(u * ux + v * uy, mask)
    adv_v = dealias(u * vx + v * vy, mask)

    du = -adv_u + nu * lapu
    dv = -adv_v + nu * lapv
    return du, dv

def rk4_step(u, v, dt, nu, kx, ky, mask):
    k1u, k1v = rhs(u, v, nu, kx, ky, mask)
    k2u, k2v = rhs(u + 0.5*dt*k1u, v + 0.5*dt*k1v, nu, kx, ky, mask)
    k3u, k3v = rhs(u + 0.5*dt*k2u, v + 0.5*dt*k2v, nu, kx, ky, mask)
    k4u, k4v = rhs(u + dt*k3u, v + dt*k3v, nu, kx, ky, mask)
    un = u + (dt/6.0)*(k1u + 2*k2u + 2*k3u + k4u)
    vn = v + (dt/6.0)*(k1v + 2*k2v + 2*k3v + k4v)
    return un, vn

def make_initial(H, W, x, y, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = np.meshgrid(x, y, indexing="xy")  # (H,W)

    # smooth IC + small noise
    u0 = np.sin(X) * np.cos(Y) + 0.5*np.sin(2*X + 0.3) * np.sin(Y)
    v0 = -np.cos(X) * np.sin(Y) + 0.5*np.sin(X) * np.cos(2*Y - 0.2)
    u0 += 0.02 * rng.standard_normal(size=(H, W))
    v0 += 0.02 * rng.standard_normal(size=(H, W))
    return u0, v0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--W", type=int, default=32)
    ap.add_argument("--T", type=int, default=100, help="number of snapshots to save")
    ap.add_argument("--dt", type=float, default=0.002, help="RK4 internal dt")
    ap.add_argument("--nu", type=float, default=0.05, help="viscosity")
    ap.add_argument("--steps_per_snap", type=int, default=5, help="RK4 steps per snapshot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts_2d/burgers2d_U_TCHW.npz")
    args = ap.parse_args()

    H, W, T = args.H, args.W, args.T
    Lx, Ly = 2*np.pi, 2*np.pi
    x = np.linspace(0, Lx, W, endpoint=False)
    y = np.linspace(0, Ly, H, endpoint=False)

    kx, ky = make_wavenumbers(H, W, Lx=Lx, Ly=Ly)
    mask = make_dealias_mask(H, W)

    u, v = make_initial(H, W, x, y, seed=args.seed)

    snaps = np.zeros((T, 2, H, W), dtype=np.float32)
    t_arr = np.zeros((T,), dtype=np.float32)

    dt = float(args.dt)
    nu = float(args.nu)
    sps = int(args.steps_per_snap)

    for k in range(T):
        # Save snapshot
        snaps[k, 0] = u.astype(np.float32)
        snaps[k, 1] = v.astype(np.float32)
        t_arr[k] = k * (dt * sps)

        # Step forward
        for _ in range(sps):
            u, v = rk4_step(u, v, dt, nu, kx, ky, mask)

            # Hard safety: break if NaN appears
            if not (np.isfinite(u).all() and np.isfinite(v).all()):
                raise RuntimeError(
                    f"NaN/Inf detected during integration at snapshot {k}. "
                    f"Try increasing nu, decreasing dt, or using smaller steps_per_snap."
                )

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    np.savez(
        args.out,
        U=snaps,
        x=x.astype(np.float32),
        y=y.astype(np.float32),
        t=t_arr.astype(np.float32),
        nu=np.float32(nu),
        dt=np.float32(dt),
        steps_per_snap=np.int32(sps),
    )

    # Quick sanity stats
    finite_ratio = np.isfinite(snaps).mean()
    print(f"✅ Saved: {args.out}")
    print(f"U shape: {snaps.shape} (T,2,H,W), finite_ratio={finite_ratio:.4f}")
    print(f"min/max: {snaps.min():.4f} / {snaps.max():.4f}")

if __name__ == "__main__":
    main()
