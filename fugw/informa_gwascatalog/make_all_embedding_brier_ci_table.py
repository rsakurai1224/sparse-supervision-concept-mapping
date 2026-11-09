#!/usr/bin/env python3
"""Tables of pi Brier and paired M/C/M+C gains for all Informa embeddings."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
FEATURES=['pi','pi+M','pi+C','pi+C+M']
MODELS=['BCmodernbertST','bgem3dense','clinicalbert','clinicalmodernbert','modernbertST1','modernbertST2','openai','umlsbert']
LABELS={m:m for m in MODELS}
LABELS.update(modernbertST2='ModernBERT ST2 (historical)',st2_fresh_no_prefix='ST2 (fresh, no prefix)',st2_clustering='ST2 (clustering)',st2_query_document='ST2 (query/document)')
CONTRASTS={'add_M':'pi+M','add_C':'pi+C','add_M_C':'pi+C+M'}
OUT=BASE/'embedding_brier_ci_tables'

def calculate(data,models,patterns,prefix):
    data=data[data.pattern.isin(patterns)&data.embedding.isin(models)].copy()
    assert not data.duplicated(['embedding','pattern','seed','feature_set']).any()
    seeds=sorted(data.seed.unique());expected=len(models)*len(patterns)*len(seeds)*len(FEATURES)
    assert len(data)==expected,(prefix,len(data),expected)
    means=data.groupby(['embedding','seed','feature_set']).brier.mean().reset_index()
    rng=np.random.default_rng(20261020);draws=rng.integers(0,len(seeds),(10000,len(seeds)))
    rows=[];long=[]
    def ci(x):
        x=np.asarray(x);lo,hi=np.quantile(x[draws].mean(1),[.025,.975]);return float(x.mean()),float(lo),float(hi)
    for model in models:
        p=means[means.embedding.eq(model)].pivot(index='seed',columns='feature_set',values='brier').reindex(seeds)
        row=dict(model=model,label=LABELS[model],parameter_settings=len(patterns),n_seeds=len(seeds))
        for quantity,values in [('pi_brier',p.pi)]+[(name,p.pi-p[after]) for name,after in CONTRASTS.items()]:
            mean,lo,hi=ci(values);row.update({quantity:mean,quantity+'_ci_low':lo,quantity+'_ci_high':hi})
            long.append(dict(model=model,quantity=quantity,mean=mean,ci_low=lo,ci_high=hi,settings=len(patterns),n_seeds=len(seeds)))
        assert np.isclose(row['add_M_C'],p.pi.mean()-p['pi+C+M'].mean())
        rows.append(row)
    table=pd.DataFrame(rows);table.to_csv(OUT/f'{prefix}.csv',index=False);pd.DataFrame(long).to_csv(OUT/f'{prefix}_long.csv',index=False)
    data.to_csv(OUT/f'{prefix}_source_metrics.csv',index=False)
    columns=['pi_brier','add_M','add_C','add_M_C']
    def fmt(row,column):
        sign='' if column=='pi_brier' else '+'
        return f'{row[column]:{sign}.6f} [{row[column+"_ci_low"]:{sign}.6f}, {row[column+"_ci_high"]:{sign}.6f}]'
    lines=['|Embedding model|πのみのBrier|M追加の改善量|C追加の改善量|M+C追加の改善量|','|---|---:|---:|---:|---:|']
    for row in rows:lines.append('|'+row['label']+'|'+'|'.join(fmt(row,c) for c in columns)+'|')
    (OUT/f'{prefix}.md').write_text('\n'.join(lines)+'\n')
    tex=['% Mean [95% conditional training-seed CI]. Gains: Brier(pi) - Brier(augmented LR).',r'\begin{tabular}{lcccc}',r'\hline',r'Embedding & $\pi$ Brier & $+M$ improvement & $+C$ improvement & $+(M+C)$ improvement \\',r'\hline']
    for row in rows:tex.append(row['label'].replace('_',r'\_')+' & '+' & '.join(fmt(row,c) for c in columns)+r' \\')
    tex += [r'\hline',r'\end{tabular}']
    (OUT/f'{prefix}.tex').write_text('\n'.join(tex)+'\n')
    return lines

def main():
    OUT.mkdir(exist_ok=True);source=BASE/'mesh_style_analysis/evaluation_summary.csv';raw=pd.read_csv(source,low_memory=False)
    previous_audit=json.loads((BASE/'mesh_style_analysis/report/audit.json').read_text())
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!=previous_audit['summary_sha256']:raise ValueError('Historical summary changed since audit')
    valid=raw[raw.sample_frac.eq(.05)&raw.learner.eq('logistic')&raw.stage.eq('calibrated')&raw.status.eq('completed')&raw.feature_set.isin(FEATURES)].copy()
    original_common=json.loads((BASE/'mesh_style_analysis/coverage.json').read_text())['common_parameter_settings']
    counts=valid[valid.pattern.isin(original_common)].groupby('pattern').size()
    complete=sorted(counts[counts.eq(len(MODELS)*5*4)].index)
    primary=calculate(valid,MODELS,complete,'all8_common37')
    prefix_raw=pd.read_csv(BASE/'st2_prefix_experiment/evaluation/evaluation_summary.csv')
    prefix_valid=prefix_raw[prefix_raw.sample_frac.eq(.05)&prefix_raw.learner.eq('logistic')&prefix_raw.stage.eq('calibrated')&prefix_raw.status.eq('completed')&prefix_raw.feature_set.isin(FEATURES)].copy()
    aliases={'no_prefix':'st2_fresh_no_prefix','clustering':'st2_clustering','query_document':'st2_query_document'}
    prefix_valid.embedding=prefix_valid.embedding.map(aliases)
    shared=sorted(set(prefix_valid.pattern)&set(valid.pattern))
    extended=calculate(pd.concat([valid,prefix_valid],ignore_index=True),MODELS+list(aliases.values()),shared,'all11_matched3_including_prefix')
    audit=dict(dataset='Informa--GWAS catalog',learner='logistic',probabilities='prevalence-corrected',training_fraction=.05,evaluation_fraction=.2,training_seeds=[42,43,44,45,46],bootstrap_repetitions=10000,bootstrap_seed=20261020,bootstrap_unit='paired training seeds, preserving all parameter conditions and feature sets within each draw',primary_original_common_settings=len(original_common),primary_used_settings=complete,primary_excluded_settings=sorted(set(original_common)-set(complete)),prefix_matched_settings=shared,source_summary_sha256=digest,prefix_summary_sha256=hashlib.sha256((BASE/'st2_prefix_experiment/evaluation/evaluation_summary.csv').read_bytes()).hexdigest(),scope='Conditional on the fixed evaluation split, mapping candidates, selected parameter settings and LLM references; not population or LLM-label uncertainty CIs. No multiple-comparison adjustment.')
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    lines=['# 全埋め込みモデルのBrierと特徴量追加効果','', 'Informa–GWAS catalog。正例率補正後のロジスティック回帰、学習5%（66件）・固定評価20%（265件）、学習seed42–46。πのみもπを説明変数とするLRであり、未学習の輸送スコアをそのまま確率として評価したものではない。','', '各セルは平均 [95% CI]。πのBrierは低いほど良い。改善量はBrier(π) − Brier(π+追加特徴量)で、正が改善。M+Cは両方を同時に追加した差であり、M効果とC効果の単純和ではない。','', f'## 主表：既存8モデル、共通{len(complete)}設定','', '既存の共通40設定から、全8モデル・全5seed・全4特徴量セットで学習が成立した37設定へ固定。ClinicalModernBERTで学習少数クラス不足があった3設定を全モデルから除外するため、以前の共通40設定の平均値とは一致しない。除外設定はaudit.jsonに保存した。','',*primary,'', '## Prefixを含む比較：全11実装条件、共通3設定','', 'alpha=0.1/0.5/0.9、rho=1、epsilon=0.001へ統一。ST2 historicalは従来の入力データ、freshはprefix実験で同じsnapshotから再計算した対照。historicalとfreshの推論履歴・参照ラベルは完全に同一とは保証できないため、純粋なprefix効果はfreshの3条件間で比較する。α=0は既存8モデルと共通でないため、この表から除外。','',*extended,'', '## 区間の意味','', 'パラメータ条件を等重み平均した各seedの結果を作り、同じ5seedを10,000回対応付きで再抽出するpercentile bootstrapを用いた。固定した評価集合・候補・LLM参照・選択設定に条件付けた学習seed平均の不確実性であり、概念母集団や評価集合の抽出、LLM判定誤りに対する区間ではない。5seedと少なく、探索的・多重比較補正なし。モデル間の正例率が異なるため、絶対Brierを埋め込み能力の順位と解釈しない。','', 'CSVは数値列を分離し、MarkdownとLaTeXも同じ数値から出力した。再学習・API呼び出しは行っていない。']
    (OUT/'summary_ja.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(primary));print('Excluded',audit['primary_excluded_settings']);print('Prefix shared',shared)
if __name__=='__main__':main()
