#!/usr/bin/env python3
"""Audit and summarize the completed Informa MeSH-style experiment."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,default=BASE/'mesh_style_analysis')
    args=parser.parse_args();root=args.input_dir.resolve();out=root/'report';out.mkdir(exist_ok=True)
    config=json.loads((root/'config.json').read_text())
    completion=json.loads((root/'completion.json').read_text());assert completion['status']=='completed'
    coverage=json.loads((root/'coverage.json').read_text());common=set(coverage['common_parameter_settings'])
    summary=pd.read_csv(root/'evaluation_summary.csv',low_memory=False)
    assert not summary.duplicated(['input_file','seed','sample_frac','learner','feature_set','stage']).any()
    assert (summary.status=='failed').sum()==0
    expected=0
    for fraction in config['sample_fracs']:
        specs=set()
        if 'fractions' in config['stages']:specs.add(('logistic','pi+C+M'))
        if fraction==config['comparison_frac']:
            if 'ablation' in config['stages']:
                specs.update(('logistic',v) for v in ['pi','C','M','pi+C','pi+M','C+M','pi+C+M'])
            if 'nonlinear' in config['stages']:
                specs.update((v,'+'.join(config['nonlinear_features'])) for v in config['models'])
        expected+=len(specs)*len(config['inputs'])*len(config['seeds'])
    checkpoints=list(root.glob('runs/*/alpha*/seed*/frac*/*/*/checkpoint.json'))
    assert len(checkpoints)==expected
    diagnostics=[]
    for path in checkpoints:
        check=json.loads(path.read_text())
        for filename in ['metrics.csv','model_info.json']:
            assert sha(path.parent/filename)==check['files'][filename],path
        info=json.loads((path.parent/'model_info.json').read_text())
        relative=path.relative_to(root).parts
        iterations=np.asarray(info.get('n_iter',0)).reshape(-1)
        diagnostics.append(dict(embedding=relative[1],pattern=relative[2],seed=int(relative[3][4:]),
            sample_frac=float(relative[4][4:]),feature_set=relative[5],learner=relative[6],
            skipped='reason' in info,iterations=int(iterations.max()),
            convergence_warning_count=info.get('convergence_warning_count',0),
            selected_mlp_at_limit=(relative[6]=='mlp' and iterations.max()>=config['mlp_max_iter'])))
    diagnostics=pd.DataFrame(diagnostics);diagnostics.to_csv(out/'fit_diagnostics.csv',index=False)
    metrics=['brier','log_loss','roc_auc','ap','precision_at_10']
    tables={}
    for stage in ['feature_ablation','nonlinear_comparison','sample_frac_experiments']:
        source=pd.read_csv(root/stage/'evaluation_summary.csv')
        valid=source[source.status=='completed']
        keys=['input_file','embedding','pattern','alpha','rho','epsilon','sample_frac','learner','feature_set','stage']
        calculated=valid.groupby(keys)[metrics].mean().sort_index()
        saved=pd.read_csv(root/stage/'seed_averaged_metrics.csv')
        indexed=saved.set_index(keys).sort_index()
        assert calculated.index.equals(indexed.index)
        assert np.allclose(calculated[metrics],indexed[metrics],equal_nan=True,atol=1e-12)
        shown=saved[(saved.stage=='calibrated')|(saved.learner=='raw_pi')]
        tables[stage]=shown
        shown.groupby(['sample_frac','learner','feature_set'])[metrics].mean().to_csv(out/f'{stage}_all_conditions.csv')
        balanced=shown[shown.pattern.isin(common)]
        balanced.groupby(['sample_frac','learner','feature_set'])[metrics].mean().to_csv(out/f'{stage}_common40.csv')
        balanced.groupby(['embedding','sample_frac','learner','feature_set'])[metrics].mean().to_csv(out/f'{stage}_by_embedding_common40.csv')
    f=tables['feature_ablation'];f=f[(f.stage=='calibrated')&f.pattern.isin(common)]
    best=f.groupby(['embedding','feature_set'])[['brier','log_loss']].mean().reset_index()
    rows=[]
    for embedding,g in best.groupby('embedding'):
        b=g.loc[g.brier.idxmin()];l=g.loc[g.log_loss.idxmin()]
        rows.append(dict(embedding=embedding,best_brier_features=b.feature_set,best_brier=b.brier,
                         best_log_loss_features=l.feature_set,best_log_loss=l.log_loss))
    pd.DataFrame(rows).to_csv(out/'best_features_by_embedding_common40.csv',index=False)
    nonlin=pd.read_csv(root/'nonlinear_comparison/seed_averaged_metrics.csv')
    n=nonlin[(nonlin.stage=='calibrated')&nonlin.pattern.isin(common)]
    pivot=n.pivot(index=['input_file','embedding','pattern'],columns='learner',values=['brier','log_loss'])
    differences=[]
    for learner in ['hgb','mlp']:
        for metric in ['brier','log_loss']:
            d=pivot[(metric,learner)]-pivot[(metric,'logistic')]
            differences.append(dict(learner=learner,metric=metric,mean_difference=d.mean(),
                improved=int((d < -1e-10).sum()),worsened=int((d > 1e-10).sum()),conditions=len(d)))
    pd.DataFrame(differences).to_csv(out/'nonlinear_paired_vs_logistic_common40.csv',index=False)
    correction=[]
    full=summary[(summary.status=='completed')&(summary.sample_frac==config['comparison_frac'])&
                 (summary.feature_set=='pi+C+M')&summary.pattern.isin(common)&(summary.learner!='raw_pi')]
    for learner,group in full.groupby('learner'):
        p=group.pivot(index=['input_file','seed'],columns='stage',values=['brier','log_loss'])
        # Average paired seed outcomes within a condition before comparing conditions.
        for metric in ['brier','log_loss']:
            means=p[metric].groupby('input_file').mean()
            correction.append(dict(learner=learner,metric=metric,raw_mean=means.raw.mean(),
                calibrated_mean=means.calibrated.mean(),relative_reduction=1-means.calibrated.mean()/means.raw.mean(),
                improved_conditions=int((means.calibrated<means.raw-1e-10).sum()),conditions=len(means)))
    pd.DataFrame(correction).to_csv(out/'correction_common40.csv',index=False)
    bad=diagnostics[diagnostics.selected_mlp_at_limit]
    bad.to_csv(out/'selected_mlp_at_iteration_limit.csv',index=False)
    bad_conditions=set(zip(bad.embedding,bad.pattern))
    keep=~n.apply(lambda row:(row.embedding,row.pattern) in bad_conditions,axis=1)
    n[keep].groupby('learner')[metrics].mean().to_csv(out/'nonlinear_sensitivity_common40.csv')
    prior=full.copy()
    q=prior.train_positive_rate;p=prior.positive_rate_eval
    prior['constant_prevalence_brier']=q*q-2*q*p+p
    prior=prior[prior.stage=='calibrated']
    prior.groupby(['embedding','learner'])[['brier','constant_prevalence_brier']].mean().to_csv(out/'prevalence_baseline_reference.csv')
    figures(tables,common,out)
    audit=dict(status=completion['status'],records=len(summary),failed_records=0,
        input_conditions=len(config['inputs']),embeddings=config['embedding_models'],
        common_settings=len(common),common_condition_count=len(common)*len(config['embedding_models']),
        verified_metric_and_model_info_checkpoints=len(checkpoints),prediction_hashes_verified=False,
        skipped_model_fits=int(diagnostics.skipped.sum()),
        completed_model_fits=int((~diagnostics.skipped).sum()),
        convergence_warning_count=int(diagnostics.convergence_warning_count.sum()),
        selected_final_mlp_at_iteration_limit=len(bad),
        affected_common_conditions=sum((e,p) in bad_conditions for e in config['embedding_models'] for p in common),
        seed_averages_reproduced=True,summary_sha256=sha(root/'evaluation_summary.csv'))
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))
    print('Calibration:',pd.DataFrame(correction).to_string(index=False))
    print('Sensitivity:',n[keep].groupby('learner')[['brier','log_loss']].mean().to_string())


def figures(tables,common,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=tables['nonlinear_comparison'];d=d[(d.stage=='calibrated')&d.pattern.isin(common)]
    p=d.groupby(['embedding','learner']).brier.mean().unstack()[['logistic','hgb','mlp']]
    fig,ax=plt.subplots(figsize=(11,5));p.plot.bar(ax=ax)
    ax.set(ylabel='Corrected Brier score (lower is better)',xlabel='Embedding identifier',
           title='pi+C+M; common 40 FUGW settings, seed means within each setting')
    ax.grid(axis='y',alpha=.2);fig.tight_layout()
    for suffix in ['png','pdf']:fig.savefig(out/f'nonlinear_by_embedding_common40.{suffix}',dpi=200)
    plt.close(fig)
    d=tables['feature_ablation'];d=d[(d.stage=='calibrated')&d.pattern.isin(common)]
    order=['pi','C','M','pi+C','pi+M','C+M','pi+C+M']
    p=d.groupby(['embedding','feature_set']).brier.mean().unstack().reindex(columns=order)
    fig,ax=plt.subplots(figsize=(10,6));im=ax.imshow(p,aspect='auto',cmap='viridis_r')
    ax.set_xticks(range(len(order)),order);ax.set_yticks(range(len(p)),p.index)
    for i in range(len(p)):
        for j in range(len(order)):
            ax.text(j,i,f'{p.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8,color='black')
    ax.set_title('Corrected logistic Brier; common 40 settings; lower is better')
    fig.colorbar(im,ax=ax,label='Brier');fig.tight_layout()
    for suffix in ['png','pdf']:fig.savefig(out/f'feature_ablation_common40.{suffix}',dpi=200)
    plt.close(fig)


if __name__=='__main__':main()
