"""Section 2.3 objective: latent squared sum, horizon weighted sum, batch mean."""
import numpy as np
import torch
from models import psi

HISTORICAL='historical_start_sampling'
PAPER='paper_horizon_weighting_v1'
LOSS_REDUCTION='batch_mean(horizon_weighted_sum(latent_squared_sum))'


def horizon_weights(strategy,k_max,*,dtype=torch.float32,device=None):
    if type(k_max) is not int or k_max<1:raise ValueError('k_max must be positive')
    if strategy=='base':
        w=torch.zeros(k_max,dtype=dtype,device=device);w[-1]=1
    elif strategy=='mixed':
        w=torch.full((k_max,),1./k_max,dtype=dtype,device=device)
    elif strategy=='mix2':
        w=torch.arange(1,k_max+1,dtype=dtype,device=device);w=w/w.sum()
    else:raise ValueError('Unknown horizon strategy: '+strategy)
    return w


def horizon_loss(prediction,target,strategy):
    """Inputs [batch, horizon, latent]. No latent or time averaging by MSELoss."""
    if prediction.ndim!=3 or prediction.shape!=target.shape or prediction.shape[0]<1:
        raise ValueError('Expected identical nonempty [batch,horizon,latent] tensors')
    weights=horizon_weights(strategy,prediction.shape[1],dtype=prediction.dtype,device=prediction.device)
    per_horizon=(prediction-target).square().sum(dim=-1)
    return (per_horizon*weights.unsqueeze(0)).sum(dim=1).mean()


def sample_uniform_starts(split,k_max,batch_size,rng):
    last=split-k_max-1
    if last<0 or batch_size<1:raise ValueError('No legal starting batch')
    # No strategy argument, late probability or extra model/global RNG calls.
    return rng.integers(0,last+1,size=batch_size,dtype=np.int64)


def paper_rollout_loss(field,Z,starts,k_max,dt,substeps,strategy):
    starts=torch.as_tensor(starts,dtype=torch.long,device=Z.device)
    if starts.ndim!=1 or starts.numel()<1:raise ValueError('Expected nonempty starting batch')
    z=Z[starts]
    predictions=[]
    for _ in range(k_max):
        z=psi(z,field,dt,substeps)
        predictions.append(z)  # Never detach/re-encode/replace with truth.
    prediction=torch.stack(predictions,dim=1)
    indices=starts[:,None]+torch.arange(1,k_max+1,device=Z.device)[None,:]
    target=Z[indices]
    return horizon_loss(prediction,target,strategy),prediction


def method_version(config):
    # Unversioned pre-migration configs mean historical semantics, never the new method.
    return config.get('method_version',HISTORICAL)


def contract(config):
    o=config['ode'];version=method_version(config)
    if version==PAPER:
        return {'method_version':PAPER,'strategy':config['strategy'],'k_max':o['seq_len'],
            'horizon_weights':horizon_weights(config['strategy'],o['seq_len'],dtype=torch.float64).tolist(),
            'loss_reduction':LOSS_REDUCTION,'start_sampling':'uniform',
            'legal_start_range_inclusive':[0,config['split']['train'][1]-o['seq_len']-1],
            'sampler_seed':o['sampler_seed'],'batch_size':o['batch_size'],
            'updates_per_epoch':o['updates_per_epoch']}
    if version!=HISTORICAL:raise ValueError('Unknown method_version: '+version)
    return {'method_version':HISTORICAL,'strategy':config['strategy'],'k_max':o['seq_len'],
        'horizon_weights':[1/o['seq_len']]*o['seq_len'],
        'loss_reduction':'batch_mean(horizon_mean(latent_squared_mean))',
        'start_sampling':'historical strategy-dependent start bias','sampler_seed':config['seed'],
        'batch_size':o['batch_size'],'updates_per_epoch':1}
