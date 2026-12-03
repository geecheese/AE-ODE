"""Ordered, vector-valued reference-Jacobian decomposition; no training operations."""
import numpy as np
import torch


def spectral(matrix):
    return float(np.linalg.svd(matrix,compute_uv=False)[0])


def ratios(numerators,denominators,threshold):
    n,d=np.asarray(numerators),np.asarray(denominators)
    valid=d>threshold
    value=np.full(d.shape,np.nan,dtype=np.float64)
    np.divide(n,d,out=value,where=valid)
    return value,valid


def jacobian(mapping,state):
    return torch.autograd.functional.jacobian(mapping,state.detach().clone().requires_grad_(True),create_graph=False).detach()


def compute(maps,reference):
    """maps[j] is the complete single-step map, not the vector field."""
    z=torch.as_tensor(reference,dtype=torch.float64)
    K=len(maps);dim=z.shape[1]
    if z.shape!=(K+1,dim):raise ValueError('Reference length must be K+1')
    predicted=[z[0].clone()]
    with torch.no_grad():
        for mapping in maps:predicted.append(mapping(predicted[-1]).detach())
    predicted=torch.stack(predicted)
    epsilon=predicted-z
    A=torch.stack([jacobian(mapping,z[j]) for j,mapping in enumerate(maps)])
    Ahat=torch.stack([jacobian(mapping,predicted[j]) for j,mapping in enumerate(maps)])
    with torch.no_grad():
        phi_ref=torch.stack([mapping(z[j]) for j,mapping in enumerate(maps)])
        phi_roll=torch.stack([mapping(predicted[j]) for j,mapping in enumerate(maps)])
        delta=phi_ref-z[1:]
        # Direct local nonlinear map difference; never defined by final accumulated closure.
        rho=phi_roll-phi_ref-torch.einsum('kij,kj->ki',A,epsilon[:-1])
    T=torch.zeros_like(z);Xi=torch.zeros_like(z);R=torch.zeros_like(z)
    T[0]=epsilon[0]
    for j in range(K):
        T[j+1]=A[j]@T[j]
        Xi[j+1]=A[j]@Xi[j]+delta[j]
        R[j+1]=A[j]@R[j]+rho[j]
    P=torch.eye(dim,dtype=torch.float64).repeat(K+1,1,1)
    Phat=P.clone()
    for j in range(K):
        P[j+1]=A[j]@P[j]
        Phat[j+1]=Ahat[j]@Phat[j]
    # Entries only for j<k are valid. Invalid cells are NaN, not zero contributions.
    Q=np.full((K+1,K,dim,dim),np.nan)
    C=np.full((K+1,K,dim),np.nan)
    CR=np.full_like(C,np.nan);suffix_norm=np.full((K+1,K),np.nan)
    empty=np.zeros((K+1,K),dtype=bool)
    for k in range(1,K+1):
        for j in range(k):
            product=torch.eye(dim,dtype=torch.float64)
            for ell in range(j+1,k):product=A[ell]@product
            Q[k,j]=product.numpy();C[k,j]=(product@delta[j]).numpy()
            CR[k,j]=(product@rho[j]).numpy()
            suffix_norm[k,j]=spectral(Q[k,j]);empty[k,j]=j==k-1
    Xi_explicit=np.zeros_like(z.numpy());R_explicit=np.zeros_like(z.numpy())
    for k in range(1,K+1):
        Xi_explicit[k]=C[k,:k].sum(axis=0);R_explicit[k]=CR[k,:k].sum(axis=0)
    return {'reference':z.numpy(),'predicted':predicted.numpy(),'epsilon':epsilon.numpy(),
        'A':A.numpy(),'Ahat':Ahat.numpy(),'delta':delta.numpy(),'rho':rho.numpy(),
        'phi_ref':phi_ref.numpy(),'phi_roll':phi_roll.numpy(),'T':T.numpy(),'Xi':Xi.numpy(),'R':R.numpy(),
        'P':P.numpy(),'Phat':Phat.numpy(),'Q':Q,'contributions':C,'remainder_contributions':CR,
        'suffix_spectral_norm':suffix_norm,'empty_Q':empty,
        'Xi_explicit':Xi_explicit,'R_explicit':R_explicit,
        'closure':epsilon.numpy()-T.numpy()-Xi.numpy()-R.numpy(),
        'local_closure':epsilon[1:].numpy()-np.einsum('kij,kj->ki',A.numpy(),epsilon[:-1].numpy())-delta.numpy()-rho.numpy()}


def linear_noncommuting_test():
    matrices=[torch.tensor(a,dtype=torch.float64) for a in
              [[[1.,.4],[0.,.9]],[[.8,0.],[-.3,1.1]],[[1.,-.2],[.5,.85]],[[.9,.3],[-.1,1.]]]]
    offsets=[torch.tensor(x,dtype=torch.float64) for x in [[.1,-.2],[-.05,.07],[.03,.02],[-.08,.04]]]
    maps=[lambda x,M=M,b=b:M@x+b for M,b in zip(matrices,offsets)]
    ref=np.array([[.2,-.3],[.1,-.1],[.0,.2],[-.15,.05],[.1,.1]])
    d=compute(maps,ref)
    correct=matrices[3]@matrices[2]@matrices[1]@matrices[0]
    reversed_product=matrices[0]@matrices[1]@matrices[2]@matrices[3]
    np.testing.assert_allclose(d['P'][4],correct.numpy(),atol=1e-15,rtol=1e-15)
    assert np.linalg.norm(d['P'][4]-reversed_product.numpy())>.01
    np.testing.assert_allclose(d['Q'][4,0],(matrices[3]@matrices[2]@matrices[1]).numpy(),atol=1e-15,rtol=1e-15)
    np.testing.assert_allclose(d['Xi'],d['Xi_explicit'],atol=1e-14,rtol=1e-14)
    np.testing.assert_allclose(d['R'],d['R_explicit'],atol=1e-14,rtol=1e-14)
    assert np.max(np.abs(d['rho']))<1e-14 and np.max(np.abs(d['closure']))<1e-14
    return {'passed':True,'dimension':2,'noncommuting':True,
        'wrong_reverse_product_distance':float(np.linalg.norm(correct.numpy()-reversed_product.numpy())),
        'max_rho':float(np.max(np.abs(d['rho']))),'max_closure':float(np.max(np.abs(d['closure']))),
        'max_explicit_recursive_Xi_difference':float(np.max(np.abs(d['Xi']-d['Xi_explicit'])))}


def derivative_tests(mapping,reference,strategy):
    rows=[];rng=np.random.default_rng(20261116)
    fractions=np.array([1e-1,3e-2,1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6])
    summaries=[]
    for j in [0,6,13]:
        x=torch.tensor(reference[j],dtype=torch.float64)
        A=jacobian(mapping,x)
        for direction in range(2):
            v=torch.tensor(rng.standard_normal(len(x)),dtype=torch.float64);v=v/torch.linalg.vector_norm(v)
            av=A@v;scale=max(1.,float(torch.linalg.vector_norm(x)))
            previous=None;pair_slopes=[];errors=[]
            with torch.no_grad():fx=mapping(x)
            roundoff_floor=128*np.finfo(np.float64).eps*max(scale,float(torch.linalg.vector_norm(fx)))
            for fraction in fractions:
                h=float(fraction*scale)
                with torch.no_grad():
                    plus=mapping(x+h*v);minus=mapping(x-h*v)
                    fd=(plus-minus)/(2*h)
                    fd_error=float(torch.linalg.vector_norm(fd-av))
                    taylor=float(torch.linalg.vector_norm(plus-fx-h*av))
                fd_relative=fd_error/float(torch.linalg.vector_norm(av))
                taylor_slope=None;fd_slope=None
                if previous:
                    if taylor>0 and previous['taylor']>0:
                        taylor_slope=float(np.log(previous['taylor']/taylor)/np.log(previous['h']/h))
                    if fd_error>0 and previous['fd']>0:
                        fd_slope=float(np.log(previous['fd']/fd_error)/np.log(previous['h']/h))
                    if previous['fraction']<=.03 and min(taylor,previous['taylor'])>10*roundoff_floor and taylor_slope is not None:
                        pair_slopes.append(taylor_slope)
                rows.append({'strategy':strategy,'reference_j':j,'direction':direction,'relative_h':float(fraction),'h':h,
                    'fd_absolute_error':fd_error,'fd_relative_error':fd_relative,'fd_pair_slope':fd_slope,
                    'taylor_remainder_norm':taylor,'taylor_remainder_over_h2':taylor/h**2,
                    'taylor_pair_slope':taylor_slope,'roundoff_floor':roundoff_floor,
                    'above_roundoff_guard':taylor>10*roundoff_floor})
                previous={'h':h,'taylor':taylor,'fd':fd_error,'fraction':fraction};errors.append(fd_relative)
            observed=bool(len(pair_slopes)>=2 and np.median(np.abs(np.array(pair_slopes)-2))<.3)
            summaries.append({'reference_j':j,'direction':direction,'minimum_fd_relative_error':min(errors),
                'taylor_local_pair_slopes_above_roundoff':pair_slopes,
                'clear_local_quadratic_trend':observed})
            if min(errors)>1e-6:raise AssertionError('Directional finite differences disagree with D Psi')
    return rows,summaries
