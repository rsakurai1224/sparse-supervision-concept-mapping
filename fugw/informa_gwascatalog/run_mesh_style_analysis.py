#!/usr/bin/env python3
"""MeSH-style evaluation of eight Informa--GWAS embedding models.

Strict LLM references: yes=1, related/no=0. Fixed 20% evaluation, five seeds,
training-only prevalence estimation; no separate labelled calibration pool.
Old probability results and all raw inputs remain separate from this output.
"""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import traceback

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
MESH = BASE.parent / 'mesh'
sys.path.insert(0, str(MESH))
from compare_sample_fractions import make_split
from compare_feature_combinations import (FEATURES, COMBINATIONS, atomic_csv, atomic_json,
                                          digest, calibrate, score_metrics)
from compare_nonlinear_models import fit_model, parse_features

METRICS = ['brier', 'log_loss', 'calibration_bias', 'roc_auc', 'ap', 'ap_lift',
           'precision_at_10', 'precision_at_50', 'precision_at_100', 'accuracy_at_half',
           'accuracy_top_prevalence', 'precision_top_prevalence',
           'recall_top_prevalence', 'f1_top_prevalence']


def read_input(path):
    frame = pd.read_csv(path)
    required = {'relation', *FEATURES.values()}
    if required - set(frame):
        raise ValueError(f'{path}: missing columns {sorted(required-set(frame))}')
    if 'row_id' in frame:
        raise ValueError(f'{path}: reserved row_id column')
    frame.insert(0, 'row_id', np.arange(len(frame)))
    relation = frame.relation.fillna('').astype(str).str.strip().str.lower()
    known = relation.isin(['yes', 'related', 'no'])
    audit = dict(n_raw=len(frame), n_excluded=int((~known).sum()),
                 relation_counts={str(k): int(v) for k,v in relation.value_counts().items()})
    frame = frame.loc[known].copy().reset_index(drop=True)
    frame['reference_label'] = relation.loc[known].eq('yes').to_numpy(dtype=int)
    if not np.isfinite(frame[list(FEATURES.values())].to_numpy(dtype=float)).all():
        raise ValueError(f'{path}: nonfinite features in eligible rows')
    if len(frame) < 10:
        raise ValueError(f'{path}: too few eligible rows')
    return frame, audit


def plans(args, fraction):
    result = set()
    if 'fractions' in args.stages:
        result.add(('logistic', tuple(FEATURES)))
    if fraction == args.comparison_frac:
        if 'ablation' in args.stages:
            result.update(('logistic', tuple(name.split('+'))) for name in COMBINATIONS)
        if 'nonlinear' in args.stages:
            result.update((name, tuple(args.nonlinear_features)) for name in args.models)
    return sorted(result)


def cached(folder, identity):
    try:
        check = json.loads((folder/'checkpoint.json').read_text())
        if check['identity'] != identity:
            return None
        for name, checksum in check['files'].items():
            if digest(folder/name) != checksum:
                return None
        data = pd.read_csv(folder/'metrics.csv')
        if not ((len(data)==2 and set(data.status)=={'completed'}) or
                (len(data)==1 and set(data.status)=={'skipped'})):
            return None
        return data.to_dict('records')
    except (OSError, KeyError, ValueError, pd.errors.ParserError):
        return None


def run_input(payload):
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits
    args, item = payload
    path = Path(item['path'])
    if digest(path) != item['sha256']:
        raise ValueError(f'Input changed: {path}')
    frame, audit = read_input(path)
    audit.update(embedding=item['embedding'], pattern=item['pattern'], input_file=str(path),
                 n_eligible=len(frame), positive_fraction=float(frame.reference_label.mean()))
    eval_ids, training = make_split(len(frame), args.eval_frac, args.eval_seed,
                                    args.seeds, args.sample_fracs)
    evaluation = frame.iloc[eval_ids].copy()
    truth = evaluation.reference_label.to_numpy(dtype=int)
    destination = args.output_dir/'runs'/item['embedding']/item['pattern']
    atomic_csv(evaluation, destination/'evaluation_labels.csv')
    atomic_csv(evaluation[['row_id']], destination/'evaluation_indices.csv')
    atomic_json(audit, destination/'input_audit.json')
    records = []
    for (seed, fraction), train_ids in training.items():
        requested = plans(args, fraction)
        if not requested:
            continue
        train = frame.iloc[train_ids]
        y = train.reference_label.to_numpy(dtype=int)
        counts = np.bincount(y, minlength=2)
        folds_count = min(args.cv_folds, int(counts.min()))
        prevalence = float(y.mean())
        condition = destination/f'seed{seed}'/f'frac{fraction:g}'
        atomic_csv(train[['row_id','reference_label']], condition/'training_labels.csv')
        common = dict(input_file=str(path), embedding=item['embedding'], pattern=item['pattern'],
            alpha=item['alpha'], rho=item['rho'], epsilon=item['epsilon'],
            seed=seed, sample_frac=fraction, n_raw=audit['n_raw'], n_eligible=len(frame),
            n_excluded=audit['n_excluded'], n_train=len(train), effective_cv_folds=folds_count,
            train_positive_rate=prevalence)
        baseline = dict(common, learner='raw_pi', feature_set='pi', stage='score', status='completed',
                        message='', convergence_warning_count=0, intercept_shift=np.nan)
        baseline.update(score_metrics(truth, evaluation.pi_score, prevalence, args.precision_ks,
                                      tie_seed=args.cv_seed))
        records.append(baseline)
        folds = (list(StratifiedKFold(n_splits=folds_count, shuffle=True,
                     random_state=args.cv_seed).split(train, y)) if folds_count >= 2 else None)
        for learner, features in requested:
            feature_set = '+'.join(features)
            folder = condition/feature_set/learner
            identity = dict(input_sha256=item['sha256'], seed=seed, sample_frac=fraction,
                            learner=learner, features=list(features))
            previous = cached(folder, identity)
            if previous is not None:
                records.extend(previous)
                continue
            record = dict(common, learner=learner, feature_set=feature_set)
            try:
                if folds is None:
                    message = f'Training class counts {counts.tolist()} cannot support 2-fold CV'
                    rows = [dict(record, stage='unavailable', status='skipped', message=message,
                                 n_eval=len(truth), positive_rate_eval=float(truth.mean()),
                                 convergence_warning_count=0)]
                    info = dict(reason=message, class_counts=counts.tolist())
                    files = ['metrics.csv', 'model_info.json']
                else:
                    columns = [FEATURES[key] for key in features]
                    with threadpool_limits(limits=1):
                        raw, info = fit_model(learner, train, evaluation, y, columns, folds, args)
                    corrected, shift = calibrate(raw, prevalence)
                    predictions = evaluation[['row_id','reference_label']].copy()
                    predictions['raw_pi'] = evaluation.pi_score.to_numpy()
                    rows = []
                    for stage, probability in [('raw',raw),('calibrated',corrected)]:
                        predictions[f'{stage}_probability'] = probability
                        result = dict(record, stage=stage, status='completed', message='',
                                      convergence_warning_count=info['convergence_warning_count'], intercept_shift=shift)
                        result.update(score_metrics(truth, probability, prevalence, args.precision_ks,
                                                    probability=True, tie_seed=args.cv_seed))
                        rows.append(result)
                    info.update(intercept_shift=shift, effective_cv_folds=folds_count)
                    atomic_csv(predictions, folder/'predictions.csv')
                    files = ['metrics.csv','model_info.json','predictions.csv']
                atomic_csv(pd.DataFrame(rows), folder/'metrics.csv')
                atomic_json(info, folder/'model_info.json')
                atomic_json(dict(identity=identity, files={name:digest(folder/name) for name in files}),
                            folder/'checkpoint.json')
            except Exception as exc:
                rows = [dict(record, stage='unavailable', status='failed', message=str(exc),
                             n_eval=len(truth), positive_rate_eval=float(truth.mean()), convergence_warning_count=0)]
                atomic_json(dict(error=str(exc), traceback=traceback.format_exc()), folder/'failure.json')
            records.extend(rows)
    print(f"Completed/resumed {item['embedding']} {item['pattern']}",flush=True)
    return records, audit


def stage_subset(frame, stage, args):
    if stage == 'fractions':
        return frame[(frame.learner=='raw_pi') |
                     ((frame.learner=='logistic') & (frame.feature_set=='pi+C+M'))]
    frame = frame[frame.sample_frac==args.comparison_frac]
    if stage == 'ablation':
        return frame[frame.learner.isin(['raw_pi','logistic'])]
    return frame[(frame.learner=='raw_pi') |
                 ((frame.feature_set=='+'.join(args.nonlinear_features)) & frame.learner.isin(args.models))]


def export_tables(frame, destination, common_patterns):
    atomic_csv(frame, destination/'evaluation_summary.csv')
    valid = frame[frame.status=='completed']
    keys = ['input_file','embedding','pattern','alpha','rho','epsilon','sample_frac','learner','feature_set','stage']
    means = valid.groupby(keys)[METRICS].mean().reset_index()
    seed_counts = valid.groupby(keys).seed.nunique().reset_index(name='n_successful_seeds')
    means = means.merge(seed_counts,on=keys,validate='one_to_one')
    atomic_csv(means,destination/'seed_averaged_metrics.csv')
    groups = ['embedding','sample_frac','learner','feature_set','stage']
    means.groupby(groups)[METRICS].agg(['mean','std','count']).to_csv(destination/'comparison_stats.csv')
    matched = means[means.pattern.isin(common_patterns)]
    matched.groupby(groups)[METRICS].agg(['mean','std','count']).to_csv(destination/'common_settings_stats.csv')
    atomic_csv(frame[frame.status!='completed'],destination/'unavailable_cases.csv')
    # Form differences before averaging seeds so skipped fits cannot change
    # the seed composition of a baseline comparison.
    pair_keys = ['input_file','embedding','pattern','sample_frac','seed']
    baseline = valid[valid.learner=='raw_pi'][pair_keys+METRICS]
    paired = valid[valid.learner!='raw_pi'].merge(baseline,on=pair_keys,suffixes=('','_baseline'),validate='many_to_one')
    for metric in METRICS:
        paired['delta_'+metric] = paired[metric]-paired[metric+'_baseline']
    deltas = ['delta_'+m for m in METRICS]
    averaged = paired.groupby(pair_keys[:-1]+['learner','feature_set','stage'])[deltas].mean().reset_index()
    atomic_csv(averaged,destination/'paired_vs_raw_pi.csv')
    pi_only = valid[(valid.learner=='logistic') & (valid.feature_set=='pi')]
    if len(pi_only):
        reference = pi_only[pair_keys+['stage']+METRICS]
        candidates = valid[(valid.learner!='raw_pi') &
                           ~((valid.learner=='logistic') & (valid.feature_set=='pi'))]
        versus_pi = candidates.merge(reference,on=pair_keys+['stage'],
            suffixes=('','_baseline'),validate='many_to_one')
        for metric in METRICS:
            versus_pi['delta_'+metric]=versus_pi[metric]-versus_pi[metric+'_baseline']
        atomic_csv(versus_pi,destination/'paired_vs_pi_logistic.csv')
    probabilities = valid[valid.learner!='raw_pi']
    if len(probabilities):
        stages = probabilities.pivot(index=pair_keys+['learner','feature_set'],columns='stage',values=METRICS)
        correction = pd.DataFrame({'delta_'+m:stages[(m,'calibrated')]-stages[(m,'raw')] for m in METRICS})
        atomic_csv(correction.reset_index(),destination/'calibration_paired_differences.csv')
    logistic = valid[(valid.learner=='logistic') & (valid.stage!='score')]
    if len(logistic):
        reference = logistic[pair_keys+['feature_set','stage']+METRICS]
        nonlinear = valid[valid.learner.isin(['hgb','mlp'])].merge(reference,
            on=pair_keys+['feature_set','stage'],suffixes=('','_baseline'),validate='many_to_one')
        for metric in METRICS:
            nonlinear['delta_'+metric] = nonlinear[metric]-nonlinear[metric+'_baseline']
        atomic_csv(nonlinear,destination/'paired_vs_logistic.csv')
    plot_summary(means,destination)


def plot_summary(frame,destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    shown = frame[(frame.stage=='calibrated')|(frame.learner=='raw_pi')].copy()
    shown['method'] = shown.learner+':'+shown.feature_set
    aggregate = shown.groupby(['sample_frac','method'])[['brier','log_loss','roc_auc','ap']].mean()
    for fraction, group in aggregate.groupby(level='sample_frac'):
        group = group.droplevel('sample_frac')
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for ax,metric in zip(axes.flat,['brier','log_loss','roc_auc','ap']):
            ax.bar(range(len(group)),group[metric])
            ax.set_xticks(range(len(group)),group.index,rotation=45,ha='right')
            ax.set_ylabel(metric)
            ax.grid(axis='y',alpha=.2)
        fig.suptitle(f'{destination.name}; labelled fraction={fraction:g}; mean after seed averaging')
        fig.tight_layout();fig.savefig(destination/f'comparison_frac{fraction:g}.png',dpi=180);plt.close(fig)


def summarize(records,audits,args,items):
    frame = pd.DataFrame(records)
    for metric in METRICS:
        if metric not in frame:frame[metric]=np.nan
    atomic_csv(frame,args.output_dir/'evaluation_summary.csv')
    atomic_csv(pd.DataFrame(audits),args.output_dir/'input_audit.csv')
    patterns = [set(v['pattern'] for v in items if v['embedding']==model) for model in args.embedding_models]
    common = sorted(set.intersection(*patterns))
    atomic_json(dict(common_parameter_settings=common,counts={m:sum(v['embedding']==m for v in items)
                for m in args.embedding_models}),args.output_dir/'coverage.json')
    for stage in args.stages:
        subset=stage_subset(frame,stage,args)
        stage_dir=args.output_dir/('sample_frac_experiments' if stage=='fractions' else
                                  'feature_ablation' if stage=='ablation' else 'nonlinear_comparison')
        export_tables(subset,stage_dir,common)
        for model in args.embedding_models:
            export_tables(subset[subset.embedding==model],stage_dir/model,common)
    loss = pd.read_csv(BASE/'output/M_C_distribution_fit_metrics.csv')
    loss['embedding'] = loss.pkl_filename.str.extract(r'Informa_(.*?)_features_to_GWAScatalog_')[0]
    loss = loss[loss.embedding.isin(args.embedding_models)].copy()
    loss.to_csv(args.output_dir/'loss_diagnostics_source.csv',index=False)
    loss.groupby(['embedding','alpha','rho','epsilon']).loss_total.agg(['mean','count']).to_csv(args.output_dir/'loss_diagnostics_by_model.csv')
    print('Fit status counts:',frame.groupby(['learner','status']).size().to_dict(),flush=True)
    print('Saved summaries:',args.output_dir,flush=True)
    return bool((frame.status=='failed').any())


def main():
    import inspect
    import sklearn,scipy
    from sklearn.neural_network import MLPClassifier
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=BASE/'mesh_style_analysis')
    parser.add_argument('--summarize-only',action='store_true',help='Rebuild summaries from existing metrics without fitting or changing checkpoint provenance')
    parser.add_argument('--stages',nargs='+',choices=['fractions','ablation','nonlinear'],default=['fractions','ablation','nonlinear'])
    parser.add_argument('--embedding-models',nargs='+',default=None)
    parser.add_argument('--sample-fracs',nargs='+',type=float,default=[.05,.1,.2,.4])
    parser.add_argument('--comparison-frac',type=float,default=.05)
    parser.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    parser.add_argument('--eval-frac',type=float,default=.2)
    parser.add_argument('--eval-seed',type=int,default=2026)
    parser.add_argument('--cv-folds',type=int,default=5)
    parser.add_argument('--cv-seed',type=int,default=2026)
    parser.add_argument('--model-seed',type=int,default=2026)
    parser.add_argument('--precision-ks',nargs='+',type=int,default=[10,50,100])
    parser.add_argument('--nonlinear-features',nargs='+',default=['pi','C','M'])
    parser.add_argument('--models',nargs='+',choices=['logistic','hgb','mlp'],default=['logistic','hgb','mlp'])
    parser.add_argument('--class-weight',choices=['balanced','none'],default='balanced')
    parser.add_argument('--cs',nargs='+',type=float,default=np.logspace(-4,4,10).tolist())
    parser.add_argument('--hgb-leaf-nodes',nargs='+',type=int,default=[3,7])
    parser.add_argument('--hgb-l2',nargs='+',type=float,default=[0,1,10])
    parser.add_argument('--hgb-iterations',type=int,default=200)
    parser.add_argument('--hgb-min-samples-leaf',type=int,default=20)
    parser.add_argument('--mlp-widths',nargs='+',type=int,default=[8,16])
    parser.add_argument('--mlp-alphas',nargs='+',type=float,default=[.01,.1,1])
    parser.add_argument('--mlp-max-iter',type=int,default=1000)
    parser.add_argument('--n-jobs',type=int,default=16)
    parser.add_argument('--max-inputs',type=int)
    parser.add_argument('--input-root',type=Path,default=BASE/'output')
    parser.add_argument('--judge',choices=['openai','claude'],default='openai')
    parser.add_argument('--input-glob',default=None)
    args=parser.parse_args()
    args.input_root=args.input_root.resolve()
    if args.input_glob is None:
        args.input_glob=f'alpha*/*_llmjudge_{args.judge}.csv'
    args.output_dir=args.output_dir.resolve()
    if args.summarize_only:
        from types import SimpleNamespace
        config=json.loads((args.output_dir/'config.json').read_text())
        saved=SimpleNamespace(**config);saved.output_dir=args.output_dir
        if 'modernbert' in saved.embedding_models:parser.error('Exclude duplicate model from stored results before summarizing')
        records=pd.read_csv(saved.output_dir/'evaluation_summary.csv',low_memory=False).to_dict('records')
        audits=pd.read_csv(saved.output_dir/'input_audit.csv').to_dict('records')
        return int(summarize(records,audits,saved,config['inputs']))
    args.class_weight=None if args.class_weight=='none' else args.class_weight
    args.nonlinear_features=parse_features(args.nonlinear_features)
    args.stages=sorted(set(args.stages));args.models=sorted(set(args.models))
    args.seeds=sorted(set(args.seeds));args.sample_fracs=sorted(set(args.sample_fracs))
    if not 0<args.eval_frac<1 or any(not 0<f<=1-args.eval_frac for f in args.sample_fracs):parser.error('Invalid fractions')
    if args.comparison_frac not in args.sample_fracs:parser.error('comparison-frac must be among sample-fracs')
    if min(args.n_jobs,args.cv_folds,args.hgb_iterations,args.mlp_max_iter,args.hgb_min_samples_leaf)<1 or args.cv_folds<2:parser.error('Invalid workers/fold/iteration counts')
    if min(args.seeds+[args.cv_seed,args.eval_seed,args.model_seed])<0 or min(args.precision_ks)<1:parser.error('Seeds/K out of range')
    if args.max_inputs is not None and args.max_inputs<1:parser.error('max-inputs must be positive')
    if min(args.cs)<=0 or min(args.mlp_widths)<1 or min(args.hgb_leaf_nodes)<2 or min(args.hgb_l2+args.mlp_alphas)<0:parser.error('Invalid search candidates')
    if args.class_weight and 'mlp' in args.models and 'sample_weight' not in inspect.signature(MLPClassifier.fit).parameters:parser.error('Balanced MLP requires sklearn >=1.7')
    if args.output_dir==BASE or BASE/'output'==args.output_dir or (BASE/'output') in args.output_dir.parents:parser.error('Use a separate output directory')
    import re
    items=[]
    for path in sorted(args.input_root.glob(args.input_glob)):
        model_match=re.fullmatch(r'Informa_(.*?)_features_to_GWAScatalog_\1_features_llmjudge_'+args.judge+r'.csv',path.name)
        param_match=re.fullmatch(r'alpha([\d.]+)_rho([\d.]+)_eps([\deE+.-]+)',path.parent.name)
        if not model_match or not param_match:raise ValueError(f'Unexpected input name: {path}')
        embedding=model_match.group(1)
        if embedding == 'modernbert':continue  # Duplicate model; retain clinicalmodernbert.
        if args.embedding_models and embedding not in args.embedding_models:continue
        alpha,rho,epsilon=map(float,param_match.groups())
        items.append(dict(path=str(path),sha256=digest(path),embedding=embedding,pattern=path.parent.name,
                          alpha=alpha,rho=rho,epsilon=epsilon))
    if args.max_inputs is not None:items=items[:args.max_inputs]
    if not items:parser.error('No judged inputs found')
    args.embedding_models=sorted(set(v['embedding'] for v in items))
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ['n_jobs','summarize_only']}
    config.update(inputs=items,reference_policy={'yes':1,'related':0,'no':0},
        unknown_policy='exclude before splitting; preserve original row IDs',prevalence_source='training labels only',
        cv_policy='min(requested folds, minority count); skip fits when minority count <2',
        script_sha256=digest(__file__),shared_code_sha256={p.name:digest(p) for p in [MESH/'compare_feature_combinations.py',MESH/'compare_nonlinear_models.py',MESH/'compare_sample_fractions.py']},
        versions={'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__})
    config_path=args.output_dir/'config.json'
    if args.output_dir.exists() and not config_path.is_file():parser.error('Output exists without config; use a fresh output directory')
    if config_path.is_file() and json.loads(config_path.read_text())!=config:parser.error('Resume config/code/input differs; use a new directory')
    if not config_path.exists():atomic_json(config,config_path)
    print(f'{len(items)} inputs; embeddings={args.embedding_models}; seeds={args.seeds}; fractions={args.sample_fracs}; workers={args.n_jobs}',flush=True)
    records=[];audits=[]
    if args.n_jobs==1:
        for item in items:
            result,audit=run_input((args,item));records.extend(result);audits.append(audit)
    else:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
            futures=[pool.submit(run_input,(args,item)) for item in items]
            for future in as_completed(futures):
                result,audit=future.result();records.extend(result);audits.append(audit)
    failed=summarize(records,audits,args,items)
    atomic_json(dict(status='completed_with_failures' if failed else 'completed',records=len(records),
                    input_conditions=len(items),failed_records=int(sum(v.get('status')=='failed' for v in records))),
                args.output_dir/'completion.json')
    if failed:raise SystemExit(1)


if __name__=='__main__':
    main()
