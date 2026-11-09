#!/usr/bin/env python3
"""Audit and report completed Informa ST2 prefix comparisons without refitting."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
NAMES=['no_prefix','clustering','query_document']
def report(root):
    m=pd.read_csv(root/'evaluation/evaluation_summary.csv');i=pd.read_csv(root/'report/intervals.csv');g=pd.read_csv(root/'report/feature_gains_by_parameter.csv');a=pd.read_csv(root/'evaluation/input_audit.csv')
    verified=0;checkpoints=list((root/'evaluation/runs').rglob('checkpoint.json'))
    for p in checkpoints:
        c=json.loads(p.read_text())
        for name,digest in c['files'].items():
            if hashlib.sha256((p.parent/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed artifact: '+str(p.parent/name))
            verified+=1
    if not m.status.eq('completed').all() or not a.n_excluded.eq(0).all():raise ValueError('Incomplete evaluation or references')
    if m.duplicated(['embedding','pattern','seed','sample_frac','learner','feature_set','stage']).any():raise ValueError('Duplicate metric rows')
    audit=dict(metric_rows=len(m),input_conditions=len(a),verified_checkpoints=len(checkpoints),verified_checkpoint_files=verified,failed_rows=int(m.status.eq('failed').sum()),unknown_reference_rows=int(a.n_excluded.sum()),training_seeds=sorted(map(int,m.seed.unique())),scope='Hashes verified; models not refitted; new Informa column-normalization protocol, rho=1 eps=.001, alpha 0/.1/.5/.9')
    (root/'report/completion_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    # Paired nonlinear-vs-LR differences at the same feature set and label fraction.
    subset=m[m.stage.eq('calibrated')&m.sample_frac.eq(.05)&m.feature_set.eq('pi+C+M')]
    seed=subset.groupby(['embedding','learner','seed']).brier.mean().reset_index();rng=np.random.default_rng(20261020);draws=rng.integers(0,5,(10000,5));rows=[]
    for variant,part in seed.groupby('embedding'):
        p=part.pivot(index='seed',columns='learner',values='brier').sort_index()
        for learner in ['hgb','mlp']:
            gain=(p.logistic-p[learner]).to_numpy();lo,hi=np.quantile(gain[draws].mean(1),[.025,.975]);rows.append(dict(variant=variant,learner=learner,brier_gain=gain.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(rows).to_csv(root/'report/nonlinear_paired_gains.csv',index=False)
    def fmt(row):return f'{row["mean"]:.5f} [{row.ci_low:.5f}, {row.ci_high:.5f}]'
    lines=['# Informa–GWAS: prefix実験の完了結果','', '3入力設定×4alpha=12条件、各1,326候補の全15,912候補に参照判定が揃った。評価1,680行すべてcompleted、学習720 checkpointの関連2,160ファイルのハッシュを照合。旧結果は変更していない。','', 'Nomicの同じsnapshot/768次元を固定し、no_prefix、両側clustering: 、source search_query: / target search_document: を比較。元Informaの列L2正規化を維持し、rho=1、epsilon=0.001、alpha=0/0.1/0.5/0.9。simulationのunit-energy正規化とは異なる。','', '学習割合5%では66候補、評価集合は固定20%の265候補、学習seed42–46。以下は正例率補正後のLR。yesを正例、related/noを負例とするLLM参照判定であり、専門家の正解ではない。CIは同じ5学習seedを対応付きで再抽出するpercentile bootstrap（10,000回）。固定評価集合とLLM参照に条件付けた区間であり、少数seedかつ多重比較補正なし。','', '## 平均Brier [95% CI]','', '|入力設定|pi|pi+C|pi+M|pi+C+M|','|---|---|---|---|---|']
    main=i[i.sample_frac.eq(.05)&i.learner.eq('logistic')&i.metric.eq('brier')]
    for name in NAMES:
        part=main[main.variant.eq(name)].set_index('quantity');lines.append('|'+name+'|'+'|'.join(fmt(part.loc[f]) for f in ['pi','pi+C','pi+M','pi+C+M'])+'|')
    lines+=['','## 特徴量追加の平均Brier改善 [95% CI]','','|入力設定|C追加: pi→pi+C|M追加: pi→pi+M|C追加: pi+M→全部|M追加: pi+C→全部|','|---|---|---|---|---|']
    contrasts=['C_given_pi','M_given_pi','C_given_piM','M_given_piC']
    for name in NAMES:
        part=main[main.variant.eq(name)].set_index('quantity');lines.append('|'+name+'|'+'|'.join(fmt(part.loc[f]) for f in contrasts)+'|')
    lines+=['','## alpha別の効果','','各セルはBrier改善量 [95% CI]。正は改善。','','|入力設定|alpha|C追加: pi→pi+C|M追加: pi→pi+M|C追加: pi+M→全部|','|---|---:|---|---|---|']
    for name in NAMES:
        for alpha in [0,.1,.5,.9]:
            part=g[g.variant.eq(name)&g.alpha.eq(alpha)].set_index('contrast');lines.append(f'|{name}|{alpha:g}|'+ '|'.join(fmt(part.loc[f]) for f in contrasts[:3])+'|')
    lines+=['','## モデル・文章表現に依存する効果の解釈','', '- prefixなしでは、piへのC追加は全体平均で悪化し、M追加の区間は0を含んだ。','- clusteringではM追加の平均改善は0.00106 [0.00023, 0.00227]。alpha=0.1/0.5でM追加が改善し、alpha=0.9ではpiへのC追加も改善する。とくにalpha=0.9でpi+MへCを加えた改善は0.01065 [0.00640, 0.01635]。全体でCの有効性が見えなくても特定条件で補完的な情報となる。','- query/documentではM追加の平均改善は0.00095 [0.00009, 0.00164]で、alpha=0.5/0.9でも改善する。一方、pi+MへのC追加は全体平均で悪化した。','- clusteringで全特徴量が平均Brier最小だが、pi+Mに対する改善量の全体CIは0を含むため、全alphaでCが有効という結論ではない。','- MeSHシミュレーションではprefix付きでM追加が全alphaで改善したが、実データのclusteringではalpha=0/0.9のM追加の区間は0を含む。共通概念集合を使うシミュレーションと、概念範囲・数が異なる実データでは条件が異なる。','', '## 候補構成（全候補、alpha等重み）','','|入力設定|yes|related|no|','|---|---:|---:|---:|']
    composition=[]
    for name in NAMES:
        counts=[]
        for record in a[a.embedding.eq(name)].itertuples():
            # Read judged candidates directly; avoid parsing Python repr audit dictionaries.
            f=pd.read_csv(record.input_file);counts.append(f.relation.value_counts(normalize=True).reindex(['yes','related','no'],fill_value=0))
        rates=pd.concat(counts,axis=1).mean(axis=1);composition.append(dict(variant=name,**rates.to_dict()));lines.append('|'+name+'|'+'|'.join(f'{rates[k]:.4f}' for k in ['yes','related','no'])+'|')
    pd.DataFrame(composition).to_csv(root/'report/candidate_composition.csv',index=False)
    lines+=['','正例率が入力設定間で異なるため、絶対Brierが低いことをそのままprefixのmapping能力の順位と解釈しない。判定済みペアだけの選択的評価は行わず、未知参照は0件。','', '## 学習割合の効果（pi+C+M、LR）','','|入力設定|5%|10%|20%|40%|','|---|---|---|---|---|']
    for name in NAMES:
        part=i[i.variant.eq(name)&i.learner.eq('logistic')&i.quantity.eq('pi+C+M')&i.metric.eq('brier')].set_index('sample_frac');lines.append('|'+name+'|'+'|'.join(fmt(part.loc[f]) for f in [.05,.1,.2,.4])+'|')
    lines+=['','全入力設定で、学習割合の増加とともに全特徴量LRの平均Brierは低下した。','', '## 非線形比較（5%学習、pi+C+M固定）','','|入力設定|LR|HGB|MLP|','|---|---|---|---|']
    for name in NAMES:
        part=i[i.variant.eq(name)&i.sample_frac.eq(.05)&i.quantity.eq('pi+C+M')&i.metric.eq('brier')].set_index('learner');lines.append('|'+name+'|'+'|'.join(fmt(part.loc[f]) for f in ['logistic','hgb','mlp'])+'|')
    lines+=['','3設定とも同じ全特徴量ではLRの平均Brierが最小。差の対応付きCIはnonlinear_paired_gains.csvを参照。','', '参照判定は既存判定の完全一致ペア再利用と新規Batch判定を併用。送信した固有ペアは2,388件で、全候補15,912件の個別送信に比べ件数を約85%削減した。実際の料金削減率ではない。判定の再現性やLLMによる誤りは、この分割seed CIには含まれない。']
    (root/'report/completed_results_ja.md').write_text('\n'.join(lines)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,name in zip(axes,NAMES):
        for contrast,label,color,offset in [('C_given_pi','Add C to pi','#ad6635',-.012),('M_given_pi','Add M to pi','#16858a',.012)]:
            part=g[g.variant.eq(name)&g.contrast.eq(contrast)].sort_values('alpha');ax.errorbar(part.alpha+offset,part['mean'],yerr=[part['mean']-part.ci_low,part.ci_high-part['mean']],label=label,color=color,marker='o',capsize=3)
        ax.axhline(0,color='gray',lw=.8);ax.set_title(name);ax.set_xticks([0,.1,.5,.9]);ax.set_xlabel('FUGW alpha');ax.grid(alpha=.2)
    axes[0].set_ylabel('Paired Brier reduction (positive = improvement)');axes[0].legend(fontsize=8)
    fig.suptitle('Informa-GWAS ST2: prefix and alpha effects; 95% conditional training-seed CIs');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(root/('report/effects_by_prefix_alpha.'+ext),dpi=200)
    plt.close(fig)
    print(json.dumps(audit,indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,default=BASE/'st2_prefix_experiment');args=p.parse_args();report(args.output_dir.resolve())
if __name__=='__main__':main()
