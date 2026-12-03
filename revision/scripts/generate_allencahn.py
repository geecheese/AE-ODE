"""Generate the Allen–Cahn candidate C reference trajectory."""
import argparse
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def reference(n,a,t,max_step):
    x=np.arange(n)*2*np.pi/n
    u0=a*(np.cos(x)+.5*np.sin(2*x)+.25*np.cos(3*x))
    modes=np.fft.fftfreq(n,1/n)
    keep=abs(modes)<n/4
    lap=-modes*modes

    def rhs(_,u):
        filtered=np.fft.ifft(np.fft.fft(u)*keep).real
        return np.fft.ifft((.01*lap*np.fft.fft(filtered)+np.fft.fft(filtered-filtered**3))*keep).real
    solution=solve_ivp(rhs,(t[0],t[-1]),u0,t_eval=t,method="DOP853",max_step=max_step,
                       atol=1e-14,rtol=1e-12)
    require(solution.success and solution.y.shape==(n,100),"Incomplete PDE integration")
    np.testing.assert_array_equal(solution.t,t)
    values=solution.y.T
    require(np.isfinite(values).all(),"Nonfinite PDE data")
    spectral=np.fft.fft(values,axis=1)
    require(np.max(abs(spectral[:,~keep]))/n<1e-12,"Nonperiodic spectral leakage")
    # A Fourier continuation evaluated one full period later must agree.
    shift=np.exp(2j*np.pi*modes)
    np.testing.assert_allclose(np.fft.ifft(spectral*shift,axis=1).real,values,atol=1e-13,rtol=1e-12)
    return x,values

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    time = np.arange(100, dtype=np.float64) * 0.04
    x, field = reference(128, 0.05, time, 0.005)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as destination:
        np.savez(destination, x=x, time=time, field=field)
