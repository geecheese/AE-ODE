"""Numerical routines extracted from the final boundary-85 Burgers runner."""
import math
import numpy as np
import torch
from models import AE1D, AE2D, psi
from objectives import paper_rollout_loss


def decoder_physical(ae,z,mean,std):
    return ae.decode(z)*std+mean


def physical_loss(ae,prediction,truth,mean,std,eta):
    B,K,D=prediction.shape
    decoded=decoder_physical(ae,prediction.reshape(B*K,D),mean,std).reshape_as(truth)
    # Generalize 1D sum over grid to channel+both spatial dimensions; same per-state norm.
    numerator=(decoded-truth).flatten(start_dim=2).square().sum(dim=-1)
    denominator=truth.flatten(start_dim=2).square().sum(dim=-1)+eta
    return (numerator/denominator).mean(dim=1).mean(),decoded


METHODS = ("latent_only", "physical_only", "joint")


ADAM = dict(lr=0.001, betas=(0.9, 0.999), eps=1e-8, amsgrad=False,
            maximize=False, foreach=None, capturable=False, differentiable=False, fused=None)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def normalization(u):
    train = u[:85]
    if train.ndim == 2:
        return np.asarray(train.mean()), np.asarray(train.std() + 1e-12, dtype=np.float32)
    return (train.mean(axis=(0,2,3), keepdims=True),
            train.std(axis=(0,2,3), keepdims=True) + 1e-6)


def optimizer(model, decay=0.):
    return torch.optim.Adam(model.parameters(), weight_decay=decay, **ADAM)


def step(model, opt):
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
    opt.step()
    require(bool(torch.stack([p.detach().isfinite().all() for p in model.parameters()]).all()),
            "Nonfinite parameters after optimizer update")
    coeff = min(1., 1./(norm+1e-6))
    return dict(grad_norm=norm, clip_coefficient=coeff, clipped=coeff<1., finite=True)


def losses(field, ae, train, starts, dt, eta):
    u,z,mean,std = train
    lz,pred = paper_rollout_loss(field,z,starts,10,dt,10,"mixed")
    idx = starts[:,None] + torch.arange(1,11,device=z.device)[None,:]
    lu,_ = physical_loss(ae,pred,u[idx],mean,std,eta)
    return lz,lu


def target(lz,lu,c,method,lam=1.):
    if method == "latent_only" or (method == "joint" and lam == 0):
        return lz
    return c*lu if method == "physical_only" else lz+lam*c*lu


def calibration(field,ae,train,dt):
    u,z,_,_ = train
    eta = 1e-12*float(u.double().flatten(1).square().sum(1).mean())
    with torch.no_grad():
        sz,su = map(float,losses(field,ae,train,torch.arange(75,device=u.device),dt,eta))
    floor = 128*torch.finfo(z.dtype).eps**2
    z_floor = floor*max(1.,float(z.square().sum(1).mean()))
    require(math.isfinite(sz) and math.isfinite(su) and sz>z_floor and su>floor and eta>0,
            f"Degenerate calibration sz={sz}, su={su}, eta={eta}")
    c = sz/su
    require(np.isfinite(np.float32(c)) and np.float32(c)>0,"Unrepresentable calibration ratio")
    return dict(s_z=sz,s_u=su,c=c,eta=eta,latent_floor=z_floor,physical_floor=floor)


def starts_for(case,seed):
    return np.random.default_rng(seed).integers(0,75,(case["updates"],case["batch"]),dtype=np.int64)


def rollout(field,z,dt,q=10):
    trajectory=[z]
    with torch.no_grad():
        for _ in range(14):
            trajectory.append(psi(trajectory[-1],field,dt,q))
    return torch.stack(trajectory)
