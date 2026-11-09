#!/usr/bin/env python3
"""FUGW mapping and paired C/M ablation for cached simulation embeddings."""
from pathlib import Path
import argparse,hashlib,itertools,json,sys,warnings
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV,StratifiedKFold
from sklearn.metrics import brier_score_loss,log_loss,roc_auc_score,average_precision_score
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'mesh'))
from compare_feature_combinations import calibrate
FEATURES={'pi':'pi_score','C':'c_source','M':'m_source'}
COMBINATIONS=['+'.join(c) for k in range(1,4) for c in itertools.combinations(FEATURES,k)]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def text_key(text):return hashlib.sha256(text.encode()).hexdigest()

def diagnostics(plan,ds,dt,alpha,rho,gw_loss):
    """Same node-wise square-GW decomposition and marginal KL as MeSH."""
    p=np.asarray(plan,dtype=float);u=p.sum(1);v=p.sum(0)
    raw=u*((ds*ds)@u)+p@((dt*dt)@v)-2*np.sum(p*(ds@p@dt),axis=1)
    c=raw*(gw_loss/(raw.sum()+1e-12)) if np.isfinite(gw_loss) else raw
    mass=np.maximum(u,1e-12);w=np.ones(len(u))/len(u)
    m=rho*(mass*(np.log(mass)-np.log(w))-mass+w)
    if alpha==0:c=np.zeros_like(c)
    return c,m

def normalize_features(values, mode='column_unit_energy'):
    """Column normalization followed by one scalar: mean squared row norm = 1.

    A scalar preserves all within-matrix relative distances; unlike the legacy
    column norm, the feature energy does not grow with embedding dimension / N.
    """
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Features must be a nonempty finite matrix')
    normalized=values/(np.linalg.norm(values,axis=0,keepdims=True)+1e-8)
    if mode=='column_unit_energy':
        energy=float(np.mean(np.sum(normalized**2,axis=1)))
        if not np.isfinite(energy) or energy<=0:raise ValueError('Zero feature energy')
        normalized=normalized/np.sqrt(energy)
    elif mode!='column':raise ValueError('Unknown feature normalization: '+mode)
    return normalized

def fugw_candidates(source,target,source_ids,target_ids,alpha,rho,eps,nits_bcd,nits_uot,tol_uot=None,tol_bcd=None,tol_loss=None,feature_normalization='column_unit_energy'):
    import torch
    from fugw.mappings import FUGW
    torch.set_num_threads(1)
    # Self-similarity geometry on each side, never cross-prompt or cross-side matrices.
    ds=source@source.T;dt=target@target.T
    ds=ds/(ds.max()+1e-8);dt=dt/(dt.max()+1e-8)
    assert np.allclose(ds,ds.T,atol=1e-6) and np.allclose(dt,dt.T,atol=1e-6)
    xs=normalize_features(source,feature_normalization)
    yt=normalize_features(target,feature_normalization)
    model=FUGW(alpha=alpha,rho=rho,eps=eps)
    model.fit(xs.T.astype('float32'),yt.T.astype('float32'),ds.astype('float32'),dt.astype('float32'),solver='sinkhorn',device='cpu',verbose=False,solver_params=dict(nits_bcd=nits_bcd,nits_uot=nits_uot,tol_uot=tol_uot,tol_bcd=tol_bcd,tol_loss=tol_loss))
    plan=model.pi.numpy().astype(float)
    if not np.isfinite(plan).all() or (plan<0).any() or not np.isfinite(plan.sum()) or plan.sum()<=0:
        raise ValueError('Invalid or zero-mass transport plan; no artificial replacement applied')
    if any(not np.isfinite(float(v[-1])) for v in model.loss.values()):
        raise ValueError('Non-finite final FUGW loss')
    rows,cols=linear_sum_assignment(-np.log(np.maximum(plan,1e-12)))
    gw=float(model.loss['gromov_wasserstein'][-1]);c,m=diagnostics(plan,ds,dt,alpha,rho,gw)
    correct=np.asarray(source_ids)[rows]==np.asarray(target_ids)[cols]
    result=pd.DataFrame(dict(source_row=rows,target_row=cols,source_concept=np.asarray(source_ids)[rows],target_concept=np.asarray(target_ids)[cols],reference_label=correct.astype(int),pi_score=plan[rows,cols],c_source=c[rows],m_source=m[rows]))
    # Structure comparison uses true IDs, never the estimated mapping.
    lookup={v:i for i,v in enumerate(target_ids)};order=[lookup[v] for v in source_ids]
    aligned=dt[np.ix_(order,order)];upper=np.triu_indices(len(ds),1)
    return result,dict(feature_normalization=feature_normalization,source_feature_energy=float(np.mean(np.sum(xs**2,axis=1))),target_feature_energy=float(np.mean(np.sum(yt**2,axis=1))),transport_mass=float(plan.sum()),candidate_positive_rate=float(correct.mean()),geometry_spearman=float(spearmanr(ds[upper],aligned[upper]).statistic),loss_total=float(model.loss['total'][-1]),loss_gw=gw,loss_steps=list(map(int,model.loss_steps)),source_geometry_symmetric=True,target_geometry_symmetric=True)

def split_rows(n,train_frac,eval_frac,seed):
    perm=np.random.default_rng(seed).permutation(n);nt=int(n*train_frac);ne=int(n*eval_frac)
    if min(nt,ne)<2 or nt+ne>n:raise ValueError('Invalid training/evaluation sizes')
    return np.sort(perm[ne:ne+nt]),np.sort(perm[:ne])

def scores(y,p,probability=True):
    result=dict(roc_auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else np.nan,
                ap=float(average_precision_score(y,p)) if np.sum(y)>0 else np.nan)
    if probability:result.update(brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,np.clip(p,1e-12,1-1e-12),labels=[0,1])))
    return result

def evaluate(candidates,label_seeds,train_frac,eval_frac,cs,cv_folds,context):
    records=[];predictions=[];fits=[]
    for seed in label_seeds:
        train,test=split_rows(len(candidates),train_frac,eval_frac,seed)
        train_frame=candidates.iloc[train];evaluation=candidates.iloc[test]
        y=train_frame.reference_label.to_numpy();truth=evaluation.reference_label.to_numpy()
        prevalence=float(y.mean());counts=np.bincount(y,minlength=2);folds=min(cv_folds,int(counts.min()))
        common=dict(**context,label_seed=seed,n_train=len(train),n_eval=len(test),train_positive_rate=prevalence,eval_positive_rate=float(truth.mean()),cv_folds=folds)
        constant=np.full(len(test),prevalence)
        records.append(dict(**common,feature_set='constant_prevalence',stage='probability',status='completed',**scores(truth,constant)))
        records.append(dict(**common,feature_set='raw_pi',stage='score',status='completed',**scores(truth,evaluation.pi_score,False)))
        for features in COMBINATIONS:
            if folds<2:
                records.append(dict(**common,feature_set=features,stage='unavailable',status='skipped',reason='Training minority class count <2'));continue
            columns=[FEATURES[c] for c in features.split('+')]
            cv=list(StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed).split(train_frame,y))
            search=GridSearchCV(make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=3000)),{'logisticregression__C':cs},cv=cv,scoring='neg_log_loss',n_jobs=1,error_score='raise')
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');search.fit(train_frame[columns],y)
            raw=search.predict_proba(evaluation[columns])[:,1]
            calibrated,shift=calibrate(raw,prevalence)
            fits.append(dict(**common,feature_set=features,best_C=float(search.best_params_['logisticregression__C']),cv_neg_log_loss=float(search.best_score_),warning_count=len(caught),intercept_shift=shift))
            for stage,p in [('raw',raw),('calibrated',calibrated)]:
                records.append(dict(**common,feature_set=features,stage=stage,status='completed',**scores(truth,p)))
                for row,ytrue,prob in zip(evaluation.source_row,truth,p):
                    predictions.append(dict(label_seed=seed,source_row=int(row),reference_label=int(ytrue),feature_set=features,stage=stage,probability=float(prob)))
    return pd.DataFrame(records),pd.DataFrame(predictions),pd.DataFrame(fits)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design-dir',type=Path,default=BASE/'design');parser.add_argument('--embedding-dir',type=Path,default=BASE/'embeddings');parser.add_argument('--output-dir',type=Path,default=BASE/'results_unit_energy');parser.add_argument('--models',nargs='+');parser.add_argument('--alphas',nargs='+',type=float,default=[0,.1,.5,.9]);parser.add_argument('--rho',type=float,default=1);parser.add_argument('--epsilon',type=float,default=.001);parser.add_argument('--train-frac',type=float,default=.4);parser.add_argument('--eval-frac',type=float,default=.4);parser.add_argument('--label-seeds',nargs='+',type=int,default=[42,43,44]);parser.add_argument('--cs',nargs='+',type=float,default=[.01,.1,1,10]);parser.add_argument('--cv-folds',type=int,default=3);parser.add_argument('--nits-bcd',type=int,default=10);parser.add_argument('--nits-uot',type=int,default=1000);parser.add_argument('--tol-uot',type=float);parser.add_argument('--tol-bcd',type=float);parser.add_argument('--tol-loss',type=float)
    parser.add_argument('--feature-normalization',choices=['column_unit_energy','column'],default='column_unit_energy',help='Common feature energy for all models; column reproduces the legacy scale')
    args=parser.parse_args()
    if not 0<args.train_frac<1 or not 0<args.eval_frac<1 or args.train_frac+args.eval_frac>1 or any(not 0<=a<=1 for a in args.alphas) or min(args.cs+[args.rho,args.epsilon])<=0 or args.cv_folds<2:parser.error('Invalid design/model settings')
    conditions=pd.read_csv(args.design_dir/'conditions.csv');registry=json.loads((BASE/'config/models.json').read_text());models=args.models or list(registry)
    files={m:args.embedding_dir/m/'embeddings.npz' for m in models}
    missing=[str(p) for p in files.values() if not p.exists()]
    if missing:parser.error('Embed selected models first; missing: '+', '.join(missing))
    args.output_dir.mkdir(parents=True,exist_ok=True)
    config={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items()};config.update(models=models,conditions_sha256=sha(args.design_dir/'conditions.csv'),embedding_sha256={m:sha(p) for m,p in files.items()},script_sha256=sha(__file__),calibration='mean evaluation predictions aligned to training prevalence; no evaluation labels used',geometry='within-side normalized dot-product similarities',version=2)
    config_path=args.output_dir/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:parser.error('Config/code/inputs changed; choose a fresh output directory')
    config_path.write_text(json.dumps(config,indent=2)+'\n')
    (args.output_dir/'completion.json').write_text(json.dumps(dict(status='running',models=models),indent=2)+'\n')
    all_metrics=[]
    for alias,path in files.items():
        values=np.load(path,allow_pickle=False);lookup=dict(zip(values['text_keys'],values['vectors']))
        for item in conditions.itertuples():
            if sha(item.source)!=item.source_sha256 or sha(item.target)!=item.target_sha256:raise ValueError('Text condition changed')
            source=pd.read_csv(item.source,sep='\t',keep_default_na=False);target=pd.read_csv(item.target,sep='\t',keep_default_na=False)
            xs=np.stack([lookup[text_key(t)] for t in source.text]);yt=np.stack([lookup[text_key(t)] for t in target.text])
            assert np.isfinite(xs).all() and np.isfinite(yt).all()
            for alpha in args.alphas:
                folder=args.output_dir/'runs'/alias/f'cohort{item.cohort_seed}'/item.condition/f'alpha{alpha:g}';folder.mkdir(parents=True,exist_ok=True)
                checkpoint=folder/'checkpoint.json'
                if checkpoint.exists():
                    saved=json.loads(checkpoint.read_text())
                    if all((folder/name).exists() and sha(folder/name)==value for name,value in saved['files'].items()):
                        all_metrics.append(pd.read_csv(folder/'metrics.csv'));continue
                context=dict(model=alias,cohort_seed=int(item.cohort_seed),condition=item.condition,kind=item.kind,changed_fraction=float(item.changed_fraction),alpha=alpha,rho=args.rho,epsilon=args.epsilon)
                try:
                    candidates,diagnostic=fugw_candidates(xs,yt,source.concept_ui.to_numpy(),target.concept_ui.to_numpy(),alpha,args.rho,args.epsilon,args.nits_bcd,args.nits_uot,args.tol_uot,args.tol_bcd,args.tol_loss,args.feature_normalization)
                except Exception as error:
                    failure=dict(status='failed',context=context,error_type=type(error).__name__,error=str(error))
                    (folder/'failure.json').write_text(json.dumps(failure,indent=2)+'\n')
                    (args.output_dir/'completion.json').write_text(json.dumps(failure,indent=2)+'\n')
                    raise
                candidates.to_csv(folder/'candidates.csv',index=False)
                metrics,predictions,fits=evaluate(candidates,args.label_seeds,args.train_frac,args.eval_frac,args.cs,args.cv_folds,{**context,**{k:v for k,v in diagnostic.items() if k in ['candidate_positive_rate','geometry_spearman','loss_total']}})
                metrics.to_csv(folder/'metrics.csv',index=False);predictions.to_csv(folder/'predictions.csv',index=False);fits.to_csv(folder/'fits.csv',index=False)
                (folder/'diagnostics.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
                checkpoint.write_text(json.dumps(dict(files={name:sha(folder/name) for name in ['candidates.csv','metrics.csv','predictions.csv','fits.csv','diagnostics.json']}),indent=2)+'\n')
                all_metrics.append(metrics);print(alias,item.cohort_seed,item.condition,alpha,'positive rate',diagnostic['candidate_positive_rate'],flush=True)
    result=pd.concat(all_metrics,ignore_index=True);result.to_csv(args.output_dir/'evaluation_summary.csv',index=False)
    (args.output_dir/'completion.json').write_text(json.dumps(dict(status='completed',records=len(result),skipped_rows=int(result.status.eq('skipped').sum()),models=models),indent=2)+'\n')
    print('Completed:',args.output_dir,flush=True)
if __name__=='__main__':main()
