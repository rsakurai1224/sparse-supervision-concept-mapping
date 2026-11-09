# 選択済み特徴量での勾配ブースティング木・小規模MLP比較

既存の特徴量アブレーションが終わった後、使用する特徴量を指定して実行するパイプラインです。特徴量の最良組合せを自動で決めたり、既存の `feature_ablation/`・FUGW計算・実験ファイルを変更したりしません。

## 実行例

例えば選んだ組合せが **π＋M** の場合、`mesh` 内で:

```bash
PYTHON_BIN=/home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  bash run_nonlinear_models.sh --features pi M --n-jobs 4
```

これは生のπ、同じ特徴量を使うロジスティック回帰、勾配ブースティング木（`hgb`）、小規模MLPを比較します。上記の特徴量は指定方法の例で、π＋Mが最良だと仮定していません。

既定は `sample_frac_experiments/openai/` の全入力条件、既存の全学習seed、5%ラベルです。評価集合・学習部分は既存configから再現し、保存された評価データと一致することを確認します。

BGE-M3の場合:

```bash
PYTHON_BIN=/home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  bash run_nonlinear_models.sh \
  --experiment-dir sample_frac_experiments/bgem3 \
  --features pi M --n-jobs 4
```

BGE-M3側でも既存の `sample_frac_experiments/bgem3/` と固定評価ファイルが必要です。

`--features` は必須です。例えば次を指定できます:

```bash
--features pi
--features pi C
--features pi M
--features pi C M
--features C M
--features pi+C+M
--features pi_score c_source m_source
```

C/M単独も指定できます。生πの学習不要ベースラインは、選んだ特徴量にπが含まれなくても常に比較します。

## 各モデルだけ実行する場合

```bash
# 勾配ブースティング木と生π
PYTHON_BIN=/home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  bash run_nonlinear_models.sh --features pi M --models hgb --n-jobs 4

# 小規模MLPと生π
PYTHON_BIN=/home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  bash run_nonlinear_models.sh --features pi M --models mlp --n-jobs 4
```

`--models hgb mlp` なら新しい2モデルのみ、`--models logistic hgb mlp` なら回帰との条件内比較も保存します。既定は3モデルすべてです。

## モデル・学習設定

| モデル | 設定・学習集合内で選ぶ候補 |
|---|---|
| ロジスティック回帰 | 既存パイプラインと同じL2回帰。正則化Cは10候補 |
| HistGradientBoostingClassifier | 学習率0.05、200反復、葉の最小件数20。最大葉数3/7、L2正則化0/1/10から選択 |
| MLPClassifier | 隠れ層1層、8/16ユニット、ReLU、L-BFGS、最大1,000反復。L2正則化0.01/0.1/1から選択 |

- モデル設定は層別5-fold CVの負の対数損失で選択します。評価ラベルは選択に使いません。
- 全モデルで外側の学習行・評価行・内部CV分割を共通にします。
- 補完・標準化はCVの各学習fold内だけで適合します。非線形な特徴量変換や交互作用項を追加した回帰モデルは実装していません。
- クラス重みは既定で `balanced`。MLPでも各CV学習foldのラベルから重みを計算して損失へ適用します。無重み比較は `--class-weight none` を別保存先で実行できます。
- HGBのearly stoppingは無効です。MLPはL-BFGSで、外側の評価集合を学習停止判定にも使いません。
- モデル初期化は `--model-seed`、内部CVと同点順位は `--cv-seed`（どちらも既定2026）で固定します。既存の学習seedとは別です。
- 学習後、学習部分の正例率に合わせた切片補正を適用し、補正前後を評価します。
- MLPなどの収束警告は握りつぶさず、件数と内容を `model_info.json` に保存します。警告がある結果は反復回数や正則化などを確認してください。

既存アブレーションと同じく、ROC-AUC・AP・AP lift・P@10/50/100・正例率に基づく採択の適合率/再現率/F1/正解率を保存します。回帰・HGB・MLPの確率にはBrierスコア・対数損失・平均予測確率の偏り・0.5閾値正解率も保存します。生πを確率とは扱わないため、生πのBrier/対数損失は空欄です。

## 保存先と集計

既定の保存先は:

```text
nonlinear_comparison/<埋め込みモデル>/<特徴量>/<学習モデル一覧>/
```

例えば最初の実行例は `nonlinear_comparison/openai/pi+M/hgb+logistic+mlp/` です。特徴量・モデル名は一定の順に並べます。HGBだけなら末尾は `hgb/`、MLPだけなら `mlp/` となり、別の実行が混ざりません。`--output-dir` で変更できます。

| 出力 | 内容 |
|---|---|
| `config.json` | 選択特徴量、モデル候補、元の分割設定、入力/コードのハッシュ、ライブラリバージョン |
| `evaluation_summary.csv` | 条件×seed×割合×モデル×補正段階ごとの指標 |
| `seed_averaged_metrics.csv` | 同じ入力条件内でseedを平均した指標 |
| `comparison_stats.csv` | 重なり率別の平均・SD・条件数 |
| `overall_stats.csv` | 全条件の記述的集計 |
| `paired_vs_raw_pi.csv` | 同じ条件での生πとの差 |
| `paired_vs_logistic.csv` | 同じ特徴量・補正段階の回帰モデルとの差（回帰を実行した場合） |
| `calibration_paired_differences.csv` | 同じモデル・seedでの補正後−補正前 |
| `model_comparison_frac*.png` | 重なり率別のROC-AUC/AP比較図 |

各条件の下位ディレクトリに、学習/評価インデックス、各モデルの予測、指標、選択ハイパーパラメータとCVスコア、警告情報、チェックポイントを保存します。モデル重みそのもののバイナリは保存しません。

差分は「比較対象−基準」。ROC-AUC/AP/P@Kは正、Brier/対数損失は負なら改善です。SDは共有データを使うパラメータ条件間の変動であり、独立反復や有意差を意味しません。

## 再開・動作確認

同じコマンドでモデル単位に再開できます。出力のハッシュで破損・欠落を検知したモデルは再計算します。`--n-jobs` だけは再開時に変更できます。入力・コード・特徴量・モデル設定・依存バージョンが変わった場合は別保存先が必要です。同じ保存先への同時実行は避けてください。

全条件を動かす前の確認例:

```bash
PYTHON_BIN=/home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  bash run_nonlinear_models.sh --features pi M --max-inputs 1 --seeds 42 \
  --output-dir /tmp/mesh-nonlinear-quickcheck
```

計算量を抑えた確認では `--cv-folds 2 --cs 1 --hgb-leaf-nodes 3 --hgb-l2 1 --hgb-iterations 30 --mlp-widths 8 --mlp-alphas 0.1` などを追加できます。本解析では事前に決めた候補と同じ設定を維持してください。

複数の学習割合を使うには、元の実験configに含まれる割合を `--sample-fracs 0.05 0.1 0.2 0.4` のように指定します。学習割合が異なる実行は別保存先を使います。

テスト:

```bash
MPLCONFIGDIR=/tmp/mesh-mpl OPENBLAS_NUM_THREADS=1 \
  /home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  -m unittest test_compare_nonlinear_models.py -v
```

numpy、pandas、scipy、scikit-learn、matplotlib が必要です。既定の重み付きMLPには **scikit-learn 1.7以降** が必要です。上記のPython環境で確認しています。1.6環境を使う場合は、全モデルで `--class-weight none` を指定できます。

特徴量を今回の固定評価結果で選んだ後のモデル比較は探索的評価です。最終的な「最良モデル」の性能を主張するときは、別の最終評価集合での確認も必要です。
