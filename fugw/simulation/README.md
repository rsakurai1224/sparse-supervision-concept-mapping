# MeSH由来の模擬マッピングデータの準備

情報源は `/data1/replication_king_nelson/mesh/mesh_latest/` にあるMeSH 2026のローカル書き出しに統一する。生成した文章、外部用語集、LLMによる正解判定は使用しない。元ディレクトリは変更しない。

## 作成済みカタログ

- `data/mesh_concepts.tsv`：標準名、概念ID、元の定義（ScopeNote）、同一概念の利用可能な同義語、階層番号、適格性フラグ。定義あり30,960概念。
- `data/mesh_preferred_concept_terms.tsv`：標準概念に属する169,750用語行。term UI、概念ID、原文、出典、同義語適格性を保持する。
- `data/mesh_tree_placements.tsv`：31,110 descriptorの階層位置65,360行。近接概念群の抽出に使う。階層の近さは同義性を意味しない。
- `data/provenance.json`：入力の絶対パス、ハッシュ、件数、除外規則。

利用可能な非同一・非倒置・非曖昧同義語は54,982件、対象概念は19,948件。異なる概念で同一の定義文が使われる105概念はフラグを付け、厳密な定義文条件では除外できる。正規化は空白と大文字小文字のみであり、意味的曖昧性をすべて検出するものではない。

同一descriptorに属する別conceptを同義語として混ぜると、厳密な正解ラベルが崩れる。したがって **mesh_uiとpreferred concept_uiの両方が一致する用語のみ**を採用する。Supplemental recordは324,046件あるが、提供CSVでは独自のScopeNoteがないため最初の定義文実験には使わない。Noteやmapped descriptorの定義を代用しない。

## この情報を使う実験設計

1. 同義語・定義が利用できる同一概念プールから、階層上近い別概念を含む小規模コホートを抽出する。
2. sourceを標準名に固定し、targetを同じ標準名／同一conceptの同義語／元の定義に変える。初期実験では意味を確認できない略語や生成言い換えを追加しない。
3. 概念集合と正解IDは同一に保ち、targetの表現変更割合を段階化する。全埋め込みに同じ文章を使う。表現種類が難易度順とは事前に断定しない。
4. target行を並べ替え、正解を別ファイルに保持する。IDを埋め込み文章に含めない。
5. 概念集合seedと表現割当seedを分ける。学習seedだけを独立データ反復として扱わない。
6. まず正例・負例が両方生じるかを予備実験で確認する。π、π+C、π+M、π+C+Mを同じ分割・ラベル数で比較する。小規模条件では5%に固定せず学習絶対件数を確保する。

コホート選定と実行パイプラインの実装・動作確認は完了。実モデルの埋め込み・本比較は未実行（詳細は後半）。モデルのチェックポイントと推論設定は別途既存実験設定から確認する。情報源の差とモデルの差を混同しないため、全モデル共通のデータを使う。

## 再生成

```bash
python simulation/prepare_mesh_catalog.py
```

過年度のXML・距離集計も指定ディレクトリに存在するが、語彙バージョン変更を混同しないよう、初期実験の概念情報には2026年版を使う。

# 実装済みシミュレーションパイプライン（2026-10-19）

## モデル数と実行範囲

重複した`modernbert`を除き、`clinicalmodernbert`を残したため、現在の設定は**8種類**：BCmodernbertST、bgem3dense、clinicalbert、clinicalmodernbert、modernbertST1、modernbertST2、openai、umlsbert。モデルは`config/models.json`で追加・変更できる。9種類で比較する場合は、異なる第9モデルをこのファイルへ登録する。ST1/ST2は既存スクリプトの実行例に基づく。OpenAIの新規実験はMeSHと同じ`text-embedding-3-small`を既定とするが、過去のInforma用モデルを特定したものではない。

現時点で作成済みなのは**実MeSH文章によるdesignとプログラムの動作確認**。実8モデルの推論や本比較は未実行。テストの`synthetic_fixture`はソフトウェア検証用の模擬ベクトルであり、医療概念理解の実験結果ではない。

## データ設計

- 入力：`data/mesh_concepts.tsv`のみ。生成文・外部の正解判定を使わない。
- 240概念×3コホートseed（101,102,103）。MeSH treeのCカテゴリ内で、同じ直接親を持つ複数の別概念を群として選ぶ。1群最大12概念。概念集合間の重複はあり得る。
- 正解は`mesh_ui`とpreferred `concept_ui`。各source/targetは同一の概念集合、共有率100%。異なる概念を同義語として混ぜない。
- sourceは標準名。targetは同一標準名の正常性対照、および同一概念の同義語／定義への25/50/75/100%置換。1コホート9条件、計27条件。
- 同じseedで置換対象を入れ子にし、target順を並べ替える。全モデルに同じ文章を入力する。概念IDはモデルに渡さない。
- 3つの表現間で同じ文字列が別概念と競合する同義語はコホート内で除く。意味の曖昧さを完全に排除した保証ではない。
- 表現置換は難易度を操作する候補であり、対応精度が単調に低下すると仮定しない。

## 実行（リポジトリ直下）

```bash
# カタログ（既に作成済み）
bash simulation/run_pipeline.sh catalog

# 共通文章と正解対応（既に作成済み）
bash simulation/run_pipeline.sh prepare

# まず1モデルだけ推論する例。CPUが既定。必要に応じ --device cuda:0。
bash simulation/run_pipeline.sh embed --models clinicalmodernbert --device cpu

# OpenAIはOPENAI_API_KEYを環境に設定してから明示的に選択。
# このステージはAPI呼び出しと料金を伴う。
bash simulation/run_pipeline.sh embed --models openai

# 全登録モデルを推論する場合（モデル取得/APIアクセスを含む）
bash simulation/run_pipeline.sh embed

# キャッシュ済みモデルだけ評価する例
bash simulation/run_pipeline.sh evaluate --models clinicalmodernbert
bash simulation/run_pipeline.sh report
```

複数モデルを同じ評価に含める場合：

```bash
bash simulation/run_pipeline.sh evaluate --models clinicalmodernbert bgem3dense openai
bash simulation/run_pipeline.sh report
```

`--models`省略時は登録済みの8モデルすべてを要求し、埋め込み未作成なら計算開始前にエラーを返す。評価モデル一覧やパラメータを変えるときは新しい`--output-dir`を指定する。レポートにも同じ`--results-dir`を渡す。

```bash
bash simulation/run_pipeline.sh evaluate --models bgem3dense --output-dir simulation/results_bgem3
bash simulation/run_pipeline.sh report --results-dir simulation/results_bgem3
```

Python既定：`/home/user/miniconda3/envs/gda-bipartite-310/bin/python`。`PYTHON_BIN`で変更可能。必要なものはnumpy/pandas/scipy/scikit-learn/torch/fugw/matplotlibと、対象backendのsentence-transformers/transformers/FlagEmbedding/openai/huggingface-hub。HF snapshotは解決したrevisionをmetadataへ保存して再開時にも使用する。明示的に固定する場合はregistryのrevisionにcommitを指定する。HFキャッシュは既定で`simulation/cache/huggingface/hub`。既存BGEキャッシュを読む場合は`--hf-cache-dir /media/NAS/cache/huggingface/hub --local-files-only`を指定できる。

## FUGW・予測評価

- CPU、1 thread、α=0/0.1/0.5/0.9、ρ=1、ε=0.001。既定BCD 10、UOT 1000。これらの反復上限は最適性保証ではない。
- 各集合内のL2正規化埋め込みの自己内積を幾何行列とし、最大値で正規化。行列は対称性を検査する。特徴量は列L2正規化後に共通のスカラーで平均ノルム二乗を1に揃えてFUGWへ渡す（`column_unit_energy`、NaN修正後の既定）。既存MeSHと同じ列正規化だけの場合は`--feature-normalization column`を指定する。
- 原InformaのBGE入力に見られたcross-prompt類似度は使わない。新実験の比較条件を揃えるための設計で、過去Informa入力の完全再現ではない。
- 負対数輸送値でHungarian一対一割当を行う。ID一致から正誤を確定する。
- Cは既存MeSHと同じnode-wise square-GW寄与の分解とGW損失へのスケーリング、Mはsource周辺質量のKL不一致。α=0はC=0の対照。
- π、C、Mの全7組合せを、同じsource IDの学習40%・評価40%で比較する。残り20%は使わない。学習seed42/43/44は全モデル・条件で共通。小規模条件でクラス数を確保するため、5%ではなく絶対約96ラベルを既定とした。
- 標準化はCV学習fold内、balanced L2回帰、C=0.01/0.1/1/10から学習内の負の対数損失で選ぶ。CVは少数クラス数に応じ最大3fold。2fold不可ならskipを記録し、評価集合やseedを引き直さない。
- 補正前後のBrier、対数損失、ROC-AUC、APを保存。補正は評価予測平均を学習正例率へ合わせる（評価ラベルを使わないtransductive方式）。定数の学習正例率予測と生πランキングも保存する。
- 追加効果は同じ成功seedで`Brier(π)−Brier(π+C)`、`Brier(π)−Brier(π+M)`、`Brier(π+M)−Brier(π+C+M)`、`Brier(π+C)−Brier(π+C+M)`を作る。正が改善。
- 正解IDで整列した構造順位相関、候補正例率、損失も保存。構造が似ているか、候補の正誤が変わったかを合わせて検討する。
- FUGW再計算で候補と正例率も変わる。構造だけの因果介入ではなく、表現違いで生じた誤対応をC/Mが予測できるかを調べる設計。異なるモデル間の絶対Brierだけでモデル性能を順位付けしない。

HF系は既定最大512token、APIはサービス側のトークン制限。各backendのpooling、前処理、モデルrevisionは結果解釈に含める。モデル間で同じ生文章を使っても切り詰めの影響は同一とは限らない。

## 出力・再開・検証

- `design/`：コホート別のsource、target、truth、共通texts、入力ハッシュ。
- `embeddings/<model>/`：text単位SQLiteキャッシュ、npz、モデル・revision・前処理metadata。
- `results/runs/`：候補、予測、CV設定、診断、ハッシュ付きチェックポイント。
- `results/report/`：4種類のpaired gain、確率評価、正例率と構造指標、C/M効果の図、skip一覧。

同一コマンドで埋め込み・評価を再開できる。評価設定やコード・埋め込みが変わる場合は新しい出力先が必要。独立評価前の探索的分析であり、有意差を自動的に主張しない。モデルの比較には同じ完了条件・同じ成功seedの範囲も確認する。

```bash
bash simulation/run_pipeline.sh test
MPLCONFIGDIR=/tmp/simulation-smoke-mpl OPENBLAS_NUM_THREADS=1 \
 /home/user/miniconda3/envs/gda-bipartite-310/bin/python simulation/smoke_test_pipeline.py
```

4テスト：正解ID整列と置換の入れ子、実FUGWの同一表現回復とα=0、学習評価分離と補正・paired差分、単一クラス時skip。追加のCLI smokeは模擬ベクトルで実FUGW→予測→再開→レポートを検証し、実モデル比較とは明確に区別する。

## 既存パイプライン方式での実行状況（2026-10-19）

実行方式とキャッシュの特定結果は`REFERENCE_PIPELINE_NOTES.md`。既存のSentenceTransformer / 最終4層mean pooling / BGEM3 dense / OpenAI SDK方式に合わせて実データ処理を開始した。OpenAIとBGEは同じ設定・完全一致文章の既存MeSH cacheも再利用し、出典を記録する。

現環境の名前解決・API認証の制約で8モデル完了は未達。進行状況は`local_execution_status.json`と、以下で更新できる`progress_snapshot.json`を確認する。

```bash
PYTHONPATH="$PWD/simulation/vendor" \
 /home/user/miniconda3/envs/gda-bipartite-310/bin/python simulation/refresh_progress.py
```

利用可能モデルの主計算は`results_by_model_convergence/`。tol_uot=1e-6、tol_bcd=1e-8、tol_loss=1e-8で、反復上限はBCD10/UOT1000のまま。最初の固定反復の一部出力は`results_by_model/`へ分け、混ぜない。

ネットワークとOPENAI_API_KEYが利用可能になったら、稼働中の同一モデルと競合しないタイミングで`bash simulation/run_all_models.sh`により全8モデルを再開できる。完全キャッシュ済みの埋め込みexportは変更せず、評価チェックポイントを再利用する。

```bash
# 完了したモデルだけを集計。8モデル完了かどうかをcomparison_status.jsonに明記する。
PYTHONPATH="$PWD/simulation/vendor" \
 /home/user/miniconda3/envs/gda-bipartite-310/bin/python simulation/collect_completed_models.py
```

## NaN修正後の計算

旧列正規化では特徴量の平均ノルム二乗が概ね埋め込み次元/概念数となり、小規模シミュレーションで輸送質量が崩壊し得た。既定の`column_unit_energy`は、列正規化後の行ノルム二乗の平均を計算し、その平方根で全要素を割る。source/targetそれぞれでこの規則を適用し、各平均エネルギーを1にする。各行列内の距離の比は保存される。rho=1、epsilon=0.001は変更しない。NaN/全ゼロ輸送を微小値で置換する処理やモデル別の自動設定変更は行わない。

これはFUGW入力の尺度規約の変更であり、旧結果や旧信頼区間へ部分的に混ぜてはいけない。全モデルの候補抽出・回帰・信頼区間を新規ディレクトリで再計算する。`evaluate`の既定出力は`results_unit_energy/`、`run_all_models.sh`は`results_by_model_unit_energy/<model>/`へ変更した。ハッシュによる旧ディレクトリへの上書き防止も維持する。診断に輸送質量とsource/targetの特徴量エネルギーを保存し、不正な輸送・損失は失敗として記録する。

```bash
# 既存埋め込みのみを使って1モデルを再計算（API不要）
bash simulation/run_pipeline.sh evaluate --models bgem3dense \
  --output-dir simulation/results_by_model_unit_energy/bgem3dense \
  --tol-uot 1e-6 --tol-bcd 1e-8 --tol-loss 1e-8
# NaN既発条件を含む定義100%置換、3集合×4alpha×利用可能モデル
PYTHONPATH=simulation/vendor /home/user/miniconda3/envs/gda-bipartite-310/bin/python simulation/validate_nan_fix.py
# 全27文章条件でのFUGW検証（回帰の再学習は含まない）
PYTHONPATH=simulation/vendor /home/user/miniconda3/envs/gda-bipartite-310/bin/python simulation/validate_nan_fix.py --all-conditions
```

有限な解の取得は、大域的最適性や反復上限内の収束を保証しない。検証結果は`nan_fix_validation/`、全条件の追加検証は`nan_fix_validation_all/`に保存する。

## NaN修正後の全条件・信頼区間の再計算

`report_corrected_simulation.py`は埋め込み済み6モデルの各108条件、20分割seed（1000–1019）、4特徴量セット（pi、pi+C、pi+M、pi+C+M）を再計算する。結果は`results_corrected_confidence_intervals/`。旧結果の信頼区間とは別プロトコルである。API呼び出しや埋め込み再生成は行わない。

```bash
PYTHONPATH=simulation/vendor /home/user/miniconda3/envs/gda-bipartite-310/bin/python simulation/report_corrected_simulation.py --workers 16
PYTHONPATH=simulation/vendor MPLCONFIGDIR=/tmp/fugw-simulation-mpl /home/user/miniconda3/envs/gda-bipartite-310/bin/python simulation/plot_corrected_intervals.py
```

全648 FUGW条件が正常終了。全6モデル・全20seedで回帰が成立する共通44条件を主比較とした。候補データ、CV設定、補正前後の指標、チェックポイントハッシュ、対応付きCI、集合別/alpha別効果を保存している。主CIは固定した候補での分割seedの平均に関する区間であり、概念母集団への一般化区間ではない。共通条件数は集合ごと20/20/4と偏るため、集合等重みの感度分析も参照する。

## ModernBERT ST2のprefix実験

`experiment_st2_prefix.py`は同じNomic checkpointを固定し、両側clustering: とsource search_query: / target search_document: を比較する。既存のprefixなし108条件を再利用し、新規216 FUGW条件・各20seedを計算した。データとレポートは`prefix_experiments/`に保存する。共通65条件での比較と旧6モデル共通44条件での感度分析を別保存。APIは呼ばず、ローカル重みを使う。

```bash
PYTHONPATH=simulation/vendor /home/user/miniconda3/envs/gda-bipartite-310/bin/python simulation/experiment_st2_prefix.py --workers 16
PYTHONPATH=simulation/vendor MPLCONFIGDIR=/tmp/fugw-simulation-mpl /home/user/miniconda3/envs/gda-bipartite-310/bin/python simulation/plot_st2_prefix.py
```

独立stageは`--stage embed|evaluate|report`。入力prefixはembed_conditions.pyのregistryのinput_prefixで指定し、prefixを含む設定全体がcache identityへ入る。元のモデルregistryは変更していない。sourceのquery入力は642固有テキスト、targetのdocumentと対称clusteringは各1969テキスト。候補の対応率と確率分類の評価は異なるため両方を報告する。
