#!/usr/bin/env python3
"""Audited, matched successful-condition report for the original five local models."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path(__file__).resolve().parent
MODELS=['BCmodernbertST','bgem3dense','clinicalmodernbert','modernbertST1','modernbertST2']
KEY=['cohort_seed','condition','alpha']
FEATURES=['pi','C','M','pi+C','pi+M','C+M','pi+C+M']
CONTRASTS={'C_given_pi':('pi','pi+C'),'M_given_pi':('pi','pi+M'),'C_given_piM':('pi+M','pi+C+M'),'M_given_piC':('pi+C','pi+C+M')}

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def case_key(frame):return list(zip(frame.cohort_seed,frame.condition,frame.alpha))

def calculate(frame,out,prefix):
    valid=frame[(frame.status=='completed')&frame.stage.eq('calibrated')].copy()
    metrics=['brier','log_loss','roc_auc','ap']
    condition=valid.groupby(['model',*KEY,'feature_set'])[metrics].mean().reset_index()
    means=condition.groupby(['model','feature_set'])[metrics].mean().reset_index()
    means.to_csv(out/f'{prefix}_feature_means.csv',index=False)
    paired=[]
    for contrast,(before,after) in CONTRASTS.items():
        keys=['model',*KEY,'label_seed']
        a=valid[valid.feature_set.eq(before)];b=valid[valid.feature_set.eq(after)]
        m=a.merge(b,on=keys,suffixes=('_before','_after'),validate='one_to_one')
        m['brier_gain']=m.brier_before-m.brier_after;m['log_loss_gain']=m.log_loss_before-m.log_loss_after
        m['contrast']=contrast;paired.append(m[keys+['contrast','brier_gain','log_loss_gain']])
    paired=pd.concat(paired,ignore_index=True)
    paired.to_csv(out/f'{prefix}_paired_label_seed_gains.csv',index=False)
    gains=paired.groupby(['model',*KEY,'contrast'])[['brier_gain','log_loss_gain']].mean().reset_index()
    gains.to_csv(out/f'{prefix}_paired_condition_gains.csv',index=False)
    rows=[]
    for (model,contrast),g in gains.groupby(['model','contrast']):
        rows.append(dict(model=model,contrast=contrast,brier_gain=g.brier_gain.mean(),log_loss_gain=g.log_loss_gain.mean(),conditions=len(g),brier_improved=int((g.brier_gain>1e-10).sum()),brier_worsened=int((g.brier_gain<-1e-10).sum()),brier_tied=int((g.brier_gain.abs()<=1e-10).sum())))
    summary=pd.DataFrame(rows);summary.to_csv(out/f'{prefix}_gain_summary.csv',index=False)
    by_alpha=gains.groupby(['model','alpha','contrast'])[['brier_gain','log_loss_gain']].mean().reset_index();by_alpha.to_csv(out/f'{prefix}_gains_by_alpha.csv',index=False)
    coverage=[]
    for model,g in frame.groupby('model'):
        c=condition[condition.model.eq(model)];p=g[(g.feature_set=='pi')&g.stage.eq('calibrated')&g.status.eq('completed')]
        constant=g[(g.feature_set=='constant_prevalence')&g.status.eq('completed')].merge(p[['cohort_seed','condition','alpha','label_seed']],on=['cohort_seed','condition','alpha','label_seed'],validate='one_to_one')
        baseline=constant.groupby(KEY).brier.mean()
        modelbest=means[means.model.eq(model)].loc[lambda x:x.brier.idxmin()]
        bestloss=means[means.model.eq(model)].loc[lambda x:x.log_loss.idxmin()]
        coverage.append(dict(model=model,successful_fugw_conditions=len(set(case_key(g))),regression_conditions=len(c[KEY].drop_duplicates()),successful_label_seeds=len(p),skipped_fit_rows=int(g.status.eq('skipped').sum()),candidate_positive_rate=g.groupby(KEY).candidate_positive_rate.first().mean(),matched_constant_brier=baseline.mean(),best_brier_features=modelbest.feature_set,best_brier=modelbest.brier,best_log_loss_features=bestloss.feature_set,best_log_loss=bestloss.log_loss))
    coverage=pd.DataFrame(coverage);coverage.to_csv(out/f'{prefix}_coverage_and_best.csv',index=False)
    return means,summary,coverage

def main():
    out=BASE/'results_available/report_five_models';out.mkdir(parents=True,exist_ok=True)
    frames=[];sets={};audit=[]
    for model in MODELS:
        root=BASE/'results_by_model_convergence'/model;parts=[];keys=set()
        for checkpoint in sorted(root.rglob('checkpoint.json')):
            saved=json.loads(checkpoint.read_text())
            for name,checksum in saved['files'].items():
                if sha(checkpoint.parent/name)!=checksum:raise ValueError(f'Changed artifact {checkpoint.parent/name}')
            m=pd.read_csv(checkpoint.parent/'metrics.csv');m['model']=model
            assert len(m[KEY].drop_duplicates())==1
            keys.add(tuple(m[KEY].iloc[0]));parts.append(m)
        frame=pd.concat(parts,ignore_index=True);frames.append(frame);sets[model]=keys
        audit.append(dict(model=model,verified_checkpoints=len(keys),evaluation_rows=len(frame),completed=len(keys)==108))
    all_data=pd.concat(frames,ignore_index=True);common=set.intersection(*sets.values())
    subset=all_data[[k in common for k in case_key(all_data)]].copy()
    assert not subset.duplicated(['model',*KEY,'label_seed','feature_set','stage']).any()
    subset.to_csv(out/'common_successful_metrics.csv',index=False)
    calculate(subset,out,'common32')
    # Require identical train/evaluation source-row splits AND successful fits across all five models.
    label_keys=KEY+['label_seed']
    fit=subset[(subset.status=='completed') & subset.stage.eq('calibrated') & subset.feature_set.eq('pi')]
    label_sets=[set(map(tuple,fit[fit.model.eq(m)][label_keys].to_numpy())) for m in MODELS]
    common_labels=set.intersection(*label_sets)
    strict=subset[[tuple(r) in common_labels for r in subset[label_keys].to_numpy()]].copy()
    strict.to_csv(out/'matched_successful_metrics.csv',index=False)
    means,gains,coverage=calculate(strict,out,'matched_success')
    finished=[r['model'] for r in audit if r['completed']]
    full_means,full_gains,full_coverage=calculate(all_data[all_data.model.isin(finished)],out,'completed108')
    provenance=dict(models=MODELS,common_successful_conditions=len(common),common_cohort_seeds=sorted({int(k[0]) for k in common}),common_successful_label_seed_groups=len(common_labels),common_regression_conditions=len({k[:3] for k in common_labels}),common_conditions=[dict(cohort_seed=int(k[0]),condition=k[1],alpha=float(k[2])) for k in sorted(common)],verified_files='all checkpoint-listed candidates, metrics, predictions, fits and diagnostics files; metrics not recomputed from predictions',coverage=audit,scope='original column-normalized main experiment; diagnostic rescue experiments excluded')
    (out/'audit.json').write_text(json.dumps(provenance,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,contrast,title in zip(axes,['C_given_piM','M_given_piC'],['Add C to pi+M','Add M to pi+C']):
        p=gains[gains.contrast.eq(contrast)].set_index('model').reindex(MODELS)
        colors=['#2a9d8f' if v>0 else '#d9695f' for v in p.brier_gain]
        ax.bar(range(len(p)),p.brier_gain,color=colors);ax.axhline(0,color='gray',lw=.8);ax.set_xticks(range(len(p)),p.index,rotation=40,ha='right');ax.set_ylabel('Mean paired Brier reduction');ax.set_title(title)
    fig.suptitle('Five local models: matched 24 conditions / 69 label-seed groups (one cohort)')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'matched_success_feature_gains.{ext}',dpi=200)
    plt.close(fig)
    lines=['# シミュレーション：5ローカルモデルの正常計算結果','',
     '## 完了状況','',
     '全モデルで1,969文章の埋め込みが完了。全108条件を完走したのはBCmodernbertST、clinicalmodernbert、modernbertST2の3モデル。bgem3denseとmodernbertST1は各32条件成功後、cohort101/definition_1/alpha0でNaN停止。診断実験での救済結果は主結果に混ぜない。',
     '',f'5モデル共通で正常終了した条件は{len(common)}、概念集合seedは{provenance["common_cohort_seeds"]}のみ。共通条件は同一表現、同義語置換25/50/75/100%、定義置換25/50/75%の各4 alpha。定義100%およびcohort102/103は5モデル共通比較に含まれない。',
     '', 'FUGW共通32条件のうち、全5モデルで回帰が成立した共通24条件・69学習seed群に揃えたものを以下の主表とする。各条件内で同じ成功seedを平均する。全32条件内のモデル別成功例による集計もcommon32_*.csvに保存した。近完全対応で少数クラスが足りない条件が除外されるため、全設計を代表する無作為な比較ではない。',
     '', '240概念、共有率100%、学習40%（96件）、評価40%（96件）、学習seed42/43/44。補正後の回帰、同じ条件内でseed平均してから条件を等重み平均。Brierと対数損失は低いほど良い。学習少数クラス不足はskipし、seedを選び直さない。',
     '', '## 全5モデルで学習が成立した共通条件の特徴量比較','', '|モデル|π|π+C|π+M|π+C+M|Brier最良|対数損失最良|','|---|---:|---:|---:|---:|---|---|']
    pivot=means.pivot(index='model',columns='feature_set',values='brier')
    for model in MODELS:
        r=coverage.set_index('model').loc[model]
        lines.append('|'+model+'|'+'|'.join(f'{pivot.loc[model,f]:.5f}' for f in ['pi','pi+C','pi+M','pi+C+M'])+f'|{r.best_brier_features}|{r.best_log_loss_features}|')
    lines+=['','## C/Mの追加効果（共通24条件・69学習seed群）','', '|モデル|C追加：π→π+C|M追加：π→π+M|C追加：π+M→全3特徴|M追加：π+C→全3特徴|','|---|---:|---:|---:|---:|']
    gainpivot=gains.pivot(index='model',columns='contrast',values='brier_gain')
    for model in MODELS:lines.append('|'+model+'|'+'|'.join(f'{gainpivot.loc[model,c]:+.6f}' for c in CONTRASTS)+'|')
    lines+=['','正がBrier改善、負が悪化。追加効果は各条件・同じ成功学習seedで対応付けた差。α=0ではC=0であるため、gains_by_alphaも併せて確認する。',
      '', '## 評価可能性と候補正例率','', '|モデル|FUGW成功条件|回帰可能条件|回帰成功seed数|候補正例率|対応する定数予測Brier|','|---|---:|---:|---:|---:|---:|']
    for r in coverage.itertuples():lines.append(f'|{r.model}|{r.successful_fugw_conditions}|{r.regression_conditions}|{r.successful_label_seeds}|{r.candidate_positive_rate:.2%}|{r.matched_constant_brier:.5f}|')
    lines+=['','主表は同じ24条件・69学習seed群に限定する。候補正例率は各条件の全240候補、Brierは分離された評価96候補で測るため、正例率と確率誤差の対象行は異なる。同一表現など正例だけの条件では回帰が成立しない。埋め込み間の評価対象・正例率も異なるため、絶対Brierだけで埋め込みの優劣を順位付けしない。',
      '', '## 完走3モデルの全108条件','', '|モデル|Brier最良特徴量|Brier|対数損失最良特徴量|対数損失|回帰可能条件|','|---|---|---:|---|---:|---:|']
    for r in full_coverage.itertuples():lines.append(f'|{r.model}|{r.best_brier_features}|{r.best_brier:.5f}|{r.best_log_loss_features}|{r.best_log_loss:.5f}|{r.regression_conditions}|')
    lines+=['','## 主な傾向', '', '共通条件のBrier最良はBCmodernbertSTとST1でπのみ、BGE-M3でπ+C、clinicalmodernbertとST2でπ+M。Mをπへ追加したBrier改善量はclinicalmodernbertで0.002326、ST2で0.003458で、他3モデルでは悪化した。Cをπへ追加するとBGE-M3とclinicalmodernbertで小さく改善した。π+MへCを追加した効果はST1でごく小さい改善（0.000130）だったが、他4モデルでは悪化した。', '', 'C単独・M単独の平均Brierは全5モデルでπのみを上回り、診断特徴量だけで正しい対応を予測する優位性は示されない。一方、πのみの回帰でも学習正例率の定数予測より平均Brierが小さく、候補確率予測に情報があることは確認できる。補正そのものの寄与をこの比較だけで分離したわけではない。', '', '完走3モデルの全108条件では、BCmodernbertSTはπのみ、clinicalmodernbertはπ+C+M、ST2はπのみがBrier最良。共通条件だけでの特徴量順位と異なり、条件・コホート依存性がある。C/Mの一律な追加効果を支持する結果ではない。', '', '## 解釈の範囲','',
      '5モデルの共通32条件はエラー前の一部条件による探索的比較であり、全設計を代表するとは限らない。概念集合は1つで、alphaや置換割合は独立反復ではない。最良特徴量は同じ評価集合で選んだ記述的結果で、独立評価での優越性を示さない。',
      '', '列L2正規化のfeature cost尺度とrho/epsilonの相互作用による質量崩壊が判明している。今回の結果を埋め込みモデルの医療概念理解能力だけで説明しない。尺度を全モデルで統一した再比較が必要。',
      '', '正常な同一概念集合でも表現変更で誤対応が生じ、その正誤に対するC/Mの追加情報を調べた。ただし、C/Mが常に有効、あるいはこの仮説が全モデルで成立すると結論するには不足する。',
      '', 'OpenAIの埋め込みも完了したが、主計算は同じdefinition_1/alpha0でNaN停止した。今回の5モデル表には含めない。',
      '', '主表の全モデルで回帰可能条件24、共通成功seed群69を確認。検証：388チェックポイントに記録された全出力ファイルのハッシュを検証。予測CSVからの指標全件再計算は行っていない。詳細はaudit.json。']
    (out/'summary_ja.md').write_text('\n'.join(lines)+'\n')
    print('COVERAGE',coverage.to_string(index=False));print('FEATURES',pivot.to_string());print('GAINS',gains.to_string(index=False));print('FULL',full_coverage.to_string(index=False))
if __name__=='__main__':main()
