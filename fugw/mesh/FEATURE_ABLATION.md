# MeSH特徴量比較パイプライン

`compare_feature_combinations.py` は、既存の `sample_frac_experiments/<model>/config.json` と固定評価集合を再利用して、生の輸送スコアと回帰モデルを比較します。既存のFUGW・予測・論文ファイルは変更しません。

比較対象:

- `raw_pi`: 生の `pi_score` による順位付け。回帰学習・確率補正なし。
- ロジスティック回帰の全7組合せ: `pi`, `C`, `M`, `pi+C`, `pi+M`, `C+M`, `pi+C+M`。
- 回帰モデルは補正前 `raw` と正例率補正後 `calibrated` の両方を評価。

ここで `pi` は抽出した対応ペアの `pi_score`、`C` は `c_source`、`M` は `m_source`。正則化の引数 `--cs` は構造寄与Cとは別です。

## 実行

numpy、pandas、scipy、scikit-learn、matplotlib が必要です。標準出力は入力条件ごとに進捗を表示します。CPUで動作し、API呼び出しやFUGWの再計算はありません。

`mesh` で、必要なパッケージを含むPython環境から実行:

```bash
bash run_feature_ablation.sh --n-jobs 4
```

この環境で動作確認したPythonを明示する場合:

```bash
PYTHON_BIN=/home/user/miniconda3/envs/pyg_torch2.5/bin/python \
  bash run_feature_ablation.sh --n-jobs 4
```

既定はOpenAIの全320条件、既存の5 seeds、5%の学習ラベルです。出力は `feature_ablation/openai/`。1 seed・1 fraction・1入力あたり7モデルを、それぞれ5-fold × 10正則化候補で学習します。全体実行には相応のCPU時間が必要です。

既存の4つの学習割合すべてを比較する場合は、最初から次のコマンドを使います:

```bash
bash run_feature_ablation.sh \
  --sample-fracs 0.05 0.1 0.2 0.4 --n-jobs 4
```

5%だけの結果がすでにある場合は、別の `--output-dir` を指定してください。設定を変えて同じ出力へ混在させることはできません。

別の埋め込みモデルの既存分割を使う場合:

```bash
bash run_feature_ablation.sh --experiment-dir sample_frac_experiments/bgem3 --n-jobs 4
```

保存先は自動的に `feature_ablation/bgem3/` になります。そのモデルの既存実験と固定評価ファイルが必要です。

軽量な動作確認は別ディレクトリで実行します:

```bash
bash run_feature_ablation.sh --max-inputs 1 --seeds 42 \
  --output-dir /tmp/mesh-ablation-quickcheck
```

## 比較を揃える方法

- 外側の学習・評価分割は `compare_sample_fractions.make_split` と既存configから再現し、保存された評価インデックスと評価データに一致することを確認します。
- 同じ入力・seed・学習割合では、全特徴量組合せが同じ学習行・評価行・層別CV分割を使います。
- L2ロジスティック回帰を使用し、正則化強度は学習集合内の負の対数損失で選択します。クラス重みは既定で `balanced`。補正効果とクラス重みの関係を調べるには `--class-weight none` を別の保存先で実行できます。
- 中央値補完と標準化をCVの各学習fold内で適合します。既存の `LogisticRegressionCV` 実装と前処理位置が異なるため、過去の結果との完全一致は意図していません。
- 正例率はその学習部分の正解ラベルだけから推定します。補正時には評価特徴量から得た予測確率の平均を合わせますが、評価ラベルは使いません。
- 同点の上位K件・採択件数は、全モデル共通のラベル非依存の乱数順で決めます。元CSVのπ降順をそのまま同点順に使うと、定数特徴量モデルにπの情報が混入するためです。
- 各条件でモデルを再学習します。単一モデルのパラメータ設定間転用を検証するパイプラインではありません。

## 出力

| ファイル | 内容 |
|---|---|
| `config.json` | 分割・モデル設定・入力/コードのSHA-256・ライブラリバージョン |
| `evaluation_summary.csv` | 入力×seed×割合×モデル×補正段階の指標 |
| `seed_averaged_metrics.csv` | seedを入力条件内で平均した値 |
| `comparison_stats.csv` | 重なり率・割合・モデル別の平均/SD/条件数 |
| `overall_stats.csv` | 全重なり率を含む記述的集計 |
| `paired_vs_raw_pi.csv` | 同一入力条件での生πとの差 |
| `paired_vs_pi_logistic.csv` | 同一入力条件・補正段階でのπのみ回帰との差 |
| `calibration_paired_differences.csv` | 同じモデル・seedでの補正後−補正前の差 |
| `feature_comparison_frac*.png` | 補正後モデルと生πのROC-AUC/APの比較図 |

各条件の下位ディレクトリに学習インデックス、予測、指標、標準化係数と回帰係数、チェックポイントも保存します。ROC-AUC、AP、AP lift、P@10/50/100に加え、回帰確率ではBrierスコア・対数損失・平均確率の偏り・0.5閾値の正解率を保存します。全方式について学習正例率から決めた上位件数による適合率・再現率・F1・正解率も保存します。

生πは正しい確率として扱えないため、Brier・対数損失などは空欄です。P@Kは評価件数がK未満なら空欄です。評価が単一クラスならROC-AUC/AP/AP liftを空欄にします。

APは `average_precision_score` です。差分は常に「比較モデル−基準」。ROC-AUC/AP/P@Kは正の差が改善、Brier/対数損失は負の差が改善です。補正は原則として順位を保つため、補正前後の違いは確率の評価を中心に解釈してください。極端な確率のクリップ・丸めによる同点は起こり得ます。

seedを平均してから条件間を集計します。SDや条件数はパラメータ感度の記述であり、独立した生物学的反復や有意差を意味しません。ハイパーパラメータや特徴量の最終選択後の主張には、独立した最終評価も必要です。

## 再開・検証

同じコマンドで再開できます。`--n-jobs` の変更は許容します。それ以外の設定・コード・入力・依存ライブラリが変わった場合は新しい保存先を指定します。完了条件の出力SHA-256を検証し、破損・欠落した条件は再計算します。学習失敗はエラー終了し、完了済み条件は残ります。二つの実行から同じ保存先へ同時書き込みしないでください。

```bash
python -m unittest test_compare_feature_combinations.py -v
```

このテストは補正の順位不変性、分割の独立性・入れ子構造、合成データでの全7組合せ・並列実行・定数C・再開・出力破損回復・入力変更拒否を確認します。
