#!/usr/bin/env python3
"""Trace actual failing FUGW cases without changing installed package files."""
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
import torch
from fugw.mappings import FUGW
import fugw.solvers.dense as dense
from run_simulation import text_key
BASE=Path(__file__).resolve().parent

def stats(t):
    a=t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)
    finite=a[np.isfinite(a)]
    return dict(dtype=str(a.dtype),shape=list(a.shape),finite=int(np.isfinite(a).sum()),nan=int(np.isnan(a).sum()),inf=int(np.isinf(a).sum()),zeros=int((a==0).sum()),minimum=float(finite.min()) if len(finite) else None,maximum=float(finite.max()) if len(finite) else None,sum=float(finite.sum()) if len(finite) else None)

def json_safe(value):
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,list):return [json_safe(v) for v in value]
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',required=True);parser.add_argument('--uot-iterations',type=int,default=1000);parser.add_argument('--double',action='store_true');parser.add_argument('--solver',default='sinkhorn',choices=['sinkhorn','mm','ibpp']);parser.add_argument('--rho',type=float,default=1);parser.add_argument('--epsilon',type=float,default=.001);parser.add_argument('--feature-normalization',choices=['column','row','column_unit_energy'],default='column');a=parser.parse_args()
    torch.set_num_threads(1)
    inventory=pd.read_csv(BASE/'design/conditions.csv');item=inventory[(inventory.cohort_seed==101)&inventory.condition.eq('definition_1')].iloc[0]
    source=pd.read_csv(item.source,sep='\t');target=pd.read_csv(item.target,sep='\t');values=np.load(BASE/'embeddings'/a.model/'embeddings.npz');lookup=dict(zip(values['text_keys'],values['vectors']))
    x=np.stack([lookup[text_key(t)] for t in source.text]);y=np.stack([lookup[text_key(t)] for t in target.text]);ds=x@x.T;dt=y@y.T;ds/=ds.max()+1e-8;dt/=dt.max()+1e-8;xs=x/(np.linalg.norm(x,axis=0,keepdims=True)+1e-8);yt=y/(np.linalg.norm(y,axis=0,keepdims=True)+1e-8)
    if a.feature_normalization=='row':xs=x;yt=y
    elif a.feature_normalization=='column_unit_energy':
        xs=xs*np.sqrt(len(x)/x.shape[1]);yt=yt*np.sqrt(len(y)/y.shape[1])
    trace=[];outer=[];original=dense.solver_sinkhorn
    def traced(*args,**kwargs):
        result=original(*args,**kwargs)
        cost=args[0] if args else kwargs['cost'];params=args[2] if len(args)>2 else kwargs['uot_params'];duals,plan=result
        exponent=duals[0][:,None]+duals[1][None,:]-cost/params[2]
        trace.append(dict(call=len(trace)+1,cost=stats(cost),rho_s=float(params[0]),rho_t=float(params[1]),epsilon=float(params[2]),dual_source=stats(duals[0]),dual_target=stats(duals[1]),exponent=stats(exponent),plan=stats(plan)))
        return result
    dense.solver_sinkhorn=traced
    if a.double:
        # FUGW's public API defaults all inputs to FP32. Override only this process.
        import fugw.mappings.dense as mappings_dense
        original_make=mappings_dense._make_tensor
        def make_double(x,device=None,dtype=None):return original_make(x,device=device,dtype=torch.float64 if dtype is None else dtype)
        mappings_dense._make_tensor=make_double
    model=FUGW(alpha=0,rho=a.rho,eps=a.epsilon)
    def callback(state):outer.append(dict(iteration=int(state['idx']),pi=stats(state['pi']),gamma=stats(state['gamma']),loss={k:float(v[-1]) for k,v in state['loss'].items()}))
    start=time.monotonic()
    model.fit(xs.T.astype('float32'),yt.T.astype('float32'),ds.astype('float32'),dt.astype('float32'),**({'source_weights':np.ones(len(x))/len(x),'target_weights':np.ones(len(y))/len(y)} if a.double else {}),solver=a.solver,device='cpu',verbose=False,solver_params=dict(nits_bcd=10,nits_uot=a.uot_iterations,tol_uot=1e-6,tol_bcd=1e-8,tol_loss=1e-8),callback_bcd=callback)
    plan=model.pi.numpy();finite=bool(np.isfinite(plan).all());summary=dict(model=a.model,condition='cohort101/definition_1/alpha0',solver=a.solver,double=a.double,rho=a.rho,epsilon=a.epsilon,feature_normalization=a.feature_normalization,uot_iterations=a.uot_iterations,elapsed=time.monotonic()-start,input_stats={k:stats(v) for k,v in dict(source_embeddings=x,target_embeddings=y,source_features=xs,target_features=yt,source_geometry=ds,target_geometry=dt).items()},transport=stats(plan),valid=finite,sinkhorn_calls=trace,outer_iterations=outer)
    if finite:
        from scipy.optimize import linear_sum_assignment
        rows,cols=linear_sum_assignment(-np.log(np.maximum(plan,1e-12)));summary['candidate_positive_rate']=float(np.mean(source.concept_ui.to_numpy()[rows]==target.concept_ui.to_numpy()[cols]))
    out=BASE/'numerical_diagnostics';out.mkdir(exist_ok=True);name=f'{a.model}_{a.solver}_{"fp64" if a.double else "fp32"}_uot{a.uot_iterations}'
    if a.rho!=1 or a.epsilon!=.001 or a.feature_normalization!='column':name+=f'_rho{a.rho:g}_eps{a.epsilon:g}_{a.feature_normalization}'
    (out/f'{name}.json').write_text(json.dumps(json_safe(summary),indent=2,allow_nan=False)+'\n');np.save(out/f'{name}_plan.npy',plan)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['input_stats','sinkhorn_calls','outer_iterations']},indent=2),flush=True)
if __name__=='__main__':main()
