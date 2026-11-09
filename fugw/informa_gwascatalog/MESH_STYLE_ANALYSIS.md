# Informa–GWAS Catalog: MeSHと揃えた新解析

旧確率評価は `probability_backup_latest.json` に記載したバックアップへ移動しました。FUGWのPKL・生の対応CSV・LLM判定CSV・入力・C/M分布診断はそのままです。旧解析のコードもバックアップ内 `scripts/` にコピーしています。

## 解析条件

- 対象は `output/alpha*/*_llmjudge_openai.csv` の353条件、8埋め込み識別名。
- strict参照ラベル: `yes=1`、`related/no=0`。判定欠損47行はラベルを捏造せず、分割前に除外。各行の元row_idを保存。
- 残った判定可能行の20%を固定評価集合（seed2026）とする。評価集合は学習seed・学習割合・特徴量・モデル間で共通。
- 学習割合は判定可能行全体に対する5/10/20/40%。各seedで入れ子の学習部分を使用。学習seedは42〜46。
- 正例率は各学習部分のラベルから推定。独立した20%の校正ラベルは使用しない。補正時に評価予測の平均を学習正例率へ合わせるが、評価ラベルは使わない。
- CVは学習データ内の層別最大5分割。補完・標準化はCVの各学習fold内で適合。少数クラス件数に応じてfoldを減らし、2分割も不可能なら当該fitを明示的にskip。
- 主指標は補正後Brier、補助指標は対数損失。モデル内の候補選択はMeSHと同じ負の対数損失。
- 回帰・木・MLPはMeSHの実装を共有し、既定のクラス重みはbalanced。MLPのbalanced重みは各学習fold内で計算。

LLM参照ラベルは、MeSHのレコードIDに基づく正解とは異なります。「実際の同一概念である」と人手で確定した評価ではありません。

## 3つの解析

1. **fractions**: π+C+Mのロジスティック回帰で5/10/20/40%の学習割合を比較。
2. **ablation**: 5%ラベルで、π、C、M、π+C、π+M、C+M、π+C+Mの全7組合せを比較。
3. **nonlinear**: MeSHで確率評価用に選んだπ+C+Mを固定し、回帰・勾配ブースティング木・小規模MLPを比較。

各解析には学習不要の生πベースラインを含め、回帰・木・MLPの補正前後も評価します。共通する学習はキャッシュを共有し、同じπ+C+M回帰を3回重複学習しません。

非線形モデルはMLP隠れ層8/16、L2正則化0.01/0.1/1、最大1000反復。木は最大葉数3/7、L2正則化0/1/10、200反復、学習率0.05。回帰の正則化Cは10候補です。設定は変更できますが、変更した場合は別出力先を使います。

## 実行

`informa_gwascatalog` 内で:

```bash
PYTHON_BIN=/home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  bash run_mesh_style_analysis.sh --n-jobs 16
```

既定で8埋め込み・全3解析を実行します。重み付きMLPに対応するscikit-learn >=1.7が必要です。上記環境で動作確認しています。

埋め込みを限定する例:

```bash
PYTHON_BIN=/home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  bash run_mesh_style_analysis.sh --embedding-models openai bgem3dense \
  --output-dir mesh_style_subset --n-jobs 8
```

8モデルは `BCmodernbertST, bgem3dense, clinicalbert, clinicalmodernbert, modernbertST1, modernbertST2, openai, umlsbert`。具体的チェックポイント名・埋め込み生成条件は識別名だけからは保証されません。

軽量確認は別保存先で:

```bash
PYTHON_BIN=/home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  bash run_mesh_style_analysis.sh --max-inputs 2 --seeds 42 \
  --sample-fracs 0.05 0.1 --cv-folds 2 --cs 1 \
  --hgb-leaf-nodes 3 --hgb-l2 1 --hgb-iterations 10 \
  --mlp-widths 4 --mlp-alphas 0.1 --mlp-max-iter 100 \
  --n-jobs 2 --output-dir /tmp/informa-mesh-style-check
```

## 出力

```text
mesh_style_analysis/
  config.json                     入力・コード・設定・ライブラリの記録
  runs/<embedding>/<FUGW設定>/     固定分割、学習行、モデル別予測・チェックポイント
  evaluation_summary.csv          重複のない全モデル評価
  input_audit.csv                 判定可能行・除外行の監査
  coverage.json                   埋め込み別条件数と共通設定
  sample_frac_experiments/         学習割合比較（全体＋埋め込み別）
  feature_ablation/                特徴量比較（全体＋埋め込み別）
  nonlinear_comparison/            モデル比較（全体＋埋め込み別）
  loss_diagnostics_source.csv      既存の損失・C/M診断のスナップショット
  loss_diagnostics_by_model.csv
  completion.json                 全解析と集計の完了状態
```

各解析ディレクトリに `evaluation_summary.csv`, `seed_averaged_metrics.csv`, `comparison_stats.csv`, `common_settings_stats.csv`, `unavailable_cases.csv`, `paired_vs_raw_pi.csv`, `calibration_paired_differences.csv` と比較図を保存します。特徴量比較にはπのみ回帰との差、非線形比較には同じ特徴量の回帰との差も保存します。

学習に使うクラスが少ないケースはskipを明示し、評価集合やseedを都合よく変更しません。重複除外後は全ステージ合計28モデルfitが少数クラス不足によりskipです。`effective_cv_folds`と`unavailable_cases.csv`で確認できます。

集計は成功したseedを条件内で平均し、次に条件間を等重み平均します。`n_successful_seeds`を保存し、基準との差分は同じ成功seed同士を先に対応付けます。生πは全seedで計算できても、不成立fitを埋めて予測性能を捏造しません。

埋め込み別の条件数が40〜48と異なるため、全件集計に加え、全8モデルに共通する40のFUGW設定だけの集計も保存します。同じ設定でも候補ペアが埋め込み間で完全一致するとは限らず、モデル・設定間でレコードが繰り返されます。SD・条件数を独立な反復や有意差と解釈しないでください。

途中再開は同じコマンドで可能。`--n-jobs`だけは変更できます。コード・入力・他設定を変える場合は新しい保存先を使います。破損・欠落チェックポイントは再計算し、学習失敗は記録して最後に終了コード1を返します。skipは失敗とは区別します。MLPの収束警告はモデルごとの `model_info.json` に保存します。

## 検証

```bash
MPLCONFIGDIR=/tmp/informa-mpl OPENBLAS_NUM_THREADS=1 \
 /home/user/miniconda3/envs/gda-bipartite-310/bin/python \
 -m unittest test_mesh_style_analysis.py -v
```

strictラベルの対応、欠損除外と元行ID、校正に学習正例率だけを使うこと、少数クラスに応じたCV、学習不能時の明示的skip、チェックポイント再利用を確認します。実データの小規模並列実行も確認しています。


2026-10-19更新：重複識別名modernbertを除外しclinicalmodernbertを保持。現行8モデルの再集計はmesh_style_analysis/report/summary_ja.md、退避先はmodel_exclusion_latest.jsonを参照。過去ログは履歴として保持。

現在の集計だけを再生成する場合：`bash run_mesh_style_analysis.sh --summarize-only`。モデル・コード変更後の新規fitは新しい`--output-dir`を指定してください。既存configの作成時コードハッシュは出典として保持しています。
