import torch

def gradient_vector(loss,parameters):
    params=list(parameters)
    grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1) for p,g in zip(params,grads)])

def gradient_stats(field,residual,balance,parameters,lambda_residual,lambda_balance,data_weight=1.):
    params=list(parameters);gd=gradient_vector(field,params);gp=gradient_vector(residual,params);gb=gradient_vector(balance,params)
    norm=lambda g:float(torch.linalg.vector_norm(g))
    cos=lambda a,b:float(torch.dot(a,b)/(torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b)).clamp_min(1e-30))
    dn,pn,bn=norm(gd),norm(gp),norm(gb);combined=lambda_residual*gp+lambda_balance*gb
    return {'data_gradient_norm':dn,'residual_gradient_norm':pn,'balance_gradient_norm':bn,
       'weighted_residual_to_data':lambda_residual*pn/max(data_weight*dn,1e-30),
       'weighted_balance_to_data':lambda_balance*bn/max(data_weight*dn,1e-30),
       'combined_physics_to_data':norm(combined)/max(data_weight*dn,1e-30),
       'residual_data_cosine':cos(gp,gd),'balance_data_cosine':cos(gb,gd),'residual_balance_cosine':cos(gp,gb),
       'physics_gradient_max_abs':float(combined.abs().max()),'data_gradient_mean_abs':float(gd.abs().mean()),
       'trainable_parameter_count':gd.numel(),'data_weight':data_weight,'lambda_residual':lambda_residual,'lambda_balance':lambda_balance}

def annealed_data_weight(old,stats,alpha=.9,lower=1e-3,upper=1e3):
    # Wang et al., algorithm1, equations40-41: reference max / unweighted data mean.
    # Here reference=weighted residual+balance, data=field MSE; ranking stays fixed.
    estimate=stats['physics_gradient_max_abs']/max(stats['data_gradient_mean_abs'],1e-12)
    value=(1-alpha)*old+alpha*estimate
    return min(upper,max(lower,value)),{'estimate':estimate,'clipped':value<lower or value>upper}
