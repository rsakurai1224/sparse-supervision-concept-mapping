#!/usr/bin/env python3
"""ID-aligned MeSH geometry diagnostics, using cached embeddings; no FUGW refit.
Pair correlations are deterministic Monte Carlo estimates; neighbours are exact
for sampled anchors within each explicitly defined node universe.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
OUT=BASE/'feature_ablation/openai/report/shared_geometry'
NAMES=['truepairs0_2','truepairs0_4','truepairs0_6','truepairs0_8','truepairs1_0']
SEEDS=[2026,2027,2028]
PAIRS=500000
ANCHORS=256

def dot_pairs(x, ids, a, b):
    out=np.empty(len(a),dtype=np.float64)
    for start in range(0,len(a),2048):
        sl=slice(start,start+2048)
        u=np.asarray(x[ids[a[sl]]],dtype=np.float64)
        v=np.asarray(x[ids[b[sl]]],dtype=np.float64)
        out[sl]=np.einsum('ij,ij->i',u,v)
    return out

def neighbour_overlap(x,y,anchors,source_ids,target_ids,ks=(10,50)):
    xs=np.asarray(x[source_ids],dtype=np.float64)
    yt=np.asarray(y[target_ids],dtype=np.float64)
    source_pos={int(v):i for i,v in enumerate(source_ids)}
    target_pos={int(v):i for i,v in enumerate(target_ids)}
    values={k:[] for k in ks}
    # Work in small batches and limit BLAS threads in the launcher.
    for start in range(0,len(anchors),16):
        batch=anchors[start:start+16]
        a=np.asarray(x[batch],dtype=np.float64)@xs.T
        b=np.asarray(y[batch],dtype=np.float64)@yt.T
        for i,record in enumerate(batch):
            a[i,source_pos[int(record)]]=-np.inf
            b[i,target_pos[int(record)]]=-np.inf
            for k in ks:
                si=source_ids[np.argpartition(a[i],-k)[-k:]]
                ti=target_ids[np.argpartition(b[i],-k)[-k:]]
                values[k].append(len(np.intersect1d(si,ti))/k)
    return {f'knn_overlap_{k}':float(np.mean(v)) for k,v in values.items()}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    x=np.load(BASE/'embeddings/openai/preferred_term.npy',mmap_mode='r')
    y=np.load(BASE/'embeddings/openai/definition.npy',mmap_mode='r')
    inp=BASE/'input/openai'
    ids={n:{side:pd.read_csv(inp/f'index_{side}_{n}.csv',header=None)[0].to_numpy(dtype=int)
            for side in ['source','target']} for n in NAMES}
    shared={n:np.intersect1d(v['source'],v['target']) for n,v in ids.items()}
    common=set.intersection(*(set(v) for v in shared.values()))
    common=np.array(sorted(common),dtype=int)
    # Confirm cached embedding origin and raw dot-product graph convention.
    checks=[]
    for n in NAMES:
        for side,arr in [('source',x),('target',y)]:
            node_ids=ids[n][side]
            feat=pd.read_csv(inp/f'feat_{side}_{n}.csv',header=None,nrows=3).to_numpy()
            assert np.allclose(feat,np.asarray(arr[node_ids[:3]]),rtol=1e-5,atol=1e-7)
            with (inp/f'dist_{side}_{n}.csv').open() as stream:
                for row in range(3):
                    observed=np.fromstring(stream.readline(),sep=',')
                    cols=np.linspace(0,len(node_ids)-1,128,dtype=int)
                    expected=np.asarray(arr[node_ids[cols]],dtype=np.float64)@np.asarray(arr[node_ids[row]],dtype=np.float64)
                    assert np.allclose(observed[cols],expected,rtol=2e-5,atol=2e-6)
                    checks.append(float(np.max(abs(observed[cols]-expected))))
    rows=[]
    for n in NAMES:
        overlap=float(n.replace('truepairs','').replace('_','.'))
        for scope,nodes in [('all_shared',shared[n]),('fixed_common',common)]:
            for seed in SEEDS:
                rng=np.random.default_rng(seed)
                a=rng.integers(len(nodes),size=PAIRS)
                b=rng.integers(len(nodes)-1,size=PAIRS)
                b+=b>=a  # diagonal excluded; uniform unordered-pair distribution, with replacement
                u=dot_pairs(x,nodes,a,b);v=dot_pairs(y,nodes,a,b)
                rows.append(dict(overlap=overlap,scope=scope,seed=seed,n_shared=len(nodes),n_sampled_pairs=PAIRS,
                                 spearman=float(spearmanr(u,v).statistic),pearson=float(pearsonr(u,v).statistic)))
            rng=np.random.default_rng(2026)
            anchors=np.sort(rng.choice(nodes,size=min(ANCHORS,len(nodes)),replace=False))
            local=neighbour_overlap(x,y,anchors,nodes,nodes)
            # Full graph neighbours can include nonshared IDs; both use the same fixed common anchors.
            for r in rows[-len(SEEDS):]:r.update(local,n_anchors=len(anchors))
            print(n,scope,rows[-1],flush=True)
        anchors=np.sort(np.random.default_rng(2026).choice(common,size=ANCHORS,replace=False))
        full=neighbour_overlap(x,y,anchors,ids[n]['source'],ids[n]['target'])
        for r in rows[-2*len(SEEDS):]:
            r.update({f'full_graph_common_anchor_{k}':v for k,v in full.items()})
    d=pd.DataFrame(rows);d.to_csv(OUT/'geometry_by_sampling_seed.csv',index=False)
    metrics=['spearman','pearson','knn_overlap_10','knn_overlap_50','full_graph_common_anchor_knn_overlap_10','full_graph_common_anchor_knn_overlap_50']
    summary=d.groupby(['overlap','scope'])[metrics].mean().reset_index()
    variability=d.groupby(['overlap','scope']).spearman.agg(['min','max']).reset_index().rename(columns={'min':'spearman_sampling_min','max':'spearman_sampling_max'})
    summary=summary.merge(variability,on=['overlap','scope'])
    c=pd.read_csv(BASE/'feature_ablation/openai/report/c_by_overlap/summary.csv')
    c=c[c.subset.eq('all_alpha')]
    joined=summary.merge(c,on='overlap',validate='many_to_one')
    joined.to_csv(OUT/'geometry_and_c_gain.csv',index=False)
    # Five overlap levels only; no p-values or independent-condition claim.
    associations=[]
    for scope,g in joined.groupby('scope'):
        for metric in metrics:
            for gain in ['pi_brier_gain','piM_brier_gain']:
                varying=np.ptp(g[metric].to_numpy())>1e-12
                associations.append(dict(scope=scope,metric=metric,gain=gain,n_overlap_levels=len(g),
                                         spearman=float(spearmanr(g[metric],g[gain]).statistic) if varying else np.nan))
    pd.DataFrame(associations).to_csv(OUT/'descriptive_associations.csv',index=False)
    sensitivity=[]
    sampled=d[d.scope.eq('all_shared')].merge(c[['overlap','pi_brier_gain','piM_brier_gain']],on='overlap')
    for seed,g in sampled.groupby('seed'):
        for gain in ['pi_brier_gain','piM_brier_gain']:
            sensitivity.append(dict(seed=seed,gain=gain,spearman=float(spearmanr(g.spearman,g[gain]).statistic)))
    pd.DataFrame(sensitivity).to_csv(OUT/'association_sampling_sensitivity.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for scope,g in joined.groupby('scope'):
        axes[0].plot(g.overlap*100,g.spearman,'o-',label=scope)
        axes[1].plot(g.overlap*100,g.knn_overlap_10,'o-',label=scope)
    g=joined[joined.scope.eq('all_shared')]
    for _,r in g.iterrows():
        axes[2].scatter(r.spearman,r.piM_brier_gain,color='#2a9d8f')
        axes[2].annotate(f'{r.overlap:.0%}',(r.spearman,r.piM_brier_gain),xytext=(4,4),textcoords='offset points',fontsize=8)
    axes[0].set(xlabel='Shared-record fraction (%)',ylabel='Aligned similarity Spearman correlation')
    axes[1].set(xlabel='Shared-record fraction (%)',ylabel='Top-10 neighbour overlap')
    axes[2].set(xlabel='Aligned similarity Spearman (all shared)',ylabel='Brier reduction: pi+M to pi+C+M')
    for ax in axes[:2]:ax.legend(fontsize=8)
    fig.suptitle('MeSH / OpenAI: shared-ID geometry versus C-feature contribution')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(OUT/f'geometry_and_c_gain.{ext}',dpi=200)
    plt.close(fig)
    (OUT/'provenance.json').write_text(json.dumps(dict(pair_sampling='500000 ordered off-diagonal pairs with replacement per seed; symmetric geometry',seeds=SEEDS,n_anchors=ANCHORS,geometry='raw dot-product similarity, as stored in dist CSV; nearest = largest',scale='FUGW positive max rescaling does not affect these rank/overlap metrics',validation_max_abs_error=max(checks),common_ids=len(common),no_fugw_refit=True),indent=2))
    print(joined[['overlap','scope',*metrics,'pi_brier_gain','piM_brier_gain']].to_string(index=False),flush=True)
if __name__=='__main__':main()
