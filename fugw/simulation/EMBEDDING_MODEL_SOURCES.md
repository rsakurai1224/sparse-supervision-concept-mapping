# 既存モデルの取得元調査（modernbert除外後は8識別名）

ローカル調査日：2026-10-19。Webや再ダウンロードは行っていない。保存コード・対応表の指定を確認したもので、すべての過去実行のrevisionを保証するものではない。

|識別名|モデル取得元の指定|埋め込みファイル（embeddings/からの相対パス）|根拠|
|---|---|---|---|
|BCmodernbertST|NeuML/bioclinical-modernbert-base-embeddings|embedding_BCmodernbertST.csv|trait_similarity_sentencebert_batched.py の既定モデル。出力識別名はCLI引数で変更可能|
|bgem3dense|BAAI/bge-m3|embedding_bgem3dense.csv|trait_similarity_colbert.py のBGEM3FlagModel|
|clinicalbert|emilyalsentzer/Bio_ClinicalBERT|20260210/embedding_05.csv|gen_fugw_inputdata.py と20260210/model_name.txt の番号5|
|clinicalmodernbert|thomas-sounack/BioClinical-ModernBERT-base|20260210/embedding_06.csv|同番号6|
|modernbert|thomas-sounack/BioClinical-ModernBERT-base|embedding_modernbert.csv|trait_similarity_modernbert_batched.py のMODEL_NAMEと出力名|
|modernbertST1|joe32140/ModernBERT-base-msmarco|embedding_modernbertST1.csv|trait_similarity_sentencebert_batched.py の実行例。過去実行ログによる確定ではない|
|modernbertST2|nomic-ai/modernbert-embed-base|embedding_modernbertST2.csv|同スクリプトの実行例。過去実行ログによる確定ではない|
|umlsbert|GanjinZero/UMLSBert_ENG|embedding_umlsbert.csv|trait_similarity_umlsbert_batched.py のMODEL_NAME|
|openai|既存Informa用ファイルのモデル名は未確認|OpenAI/trait_embeddings_20251215_emb.pkl|gen_fugw_inputdata.pyにファイル対応のみ。重みをダウンロードするローカルモデルとは区別|

HFモデルはSentenceTransformer、AutoTokenizer/AutoModelForMaskedLM、またはFlagEmbedding経由で読み込む指定。コード上のHF_HOMEは `/media/NAS/cache/huggingface`。調査時に同hubで確認できた重みディレクトリは `models--BAAI--bge-m3`。refs/main は `5617a9f61b028005a4858fdac845db406aefb181`。これは現在のキャッシュrevisionであり過去実験の証明ではない。他モデルの重みが指定パスに現在存在するとは確認できなかった。

MeSHの別実験は `fugw/mesh/embeddings/openai/metadata.json` に text-embedding-3-small を記録しているが、これをInforma用の2025年OpenAIファイルに転用して断定しない。

## 重要な解釈

- modernbert と clinicalmodernbert は記録上同じモデルID。9識別名＝9種類の異なるモデルではない。ファイル生成日やpooling等の違いは別途調査が必要。
- modernbert/UMLSBertの保存コードは最終4層平均＋padding除外mean pooling。SentenceTransformer系はモデル固有のencodeとL2正規化。学習目的だけでなく推論処理も比較に影響する。
- SentenceTransformerの現行スクリプトは埋め込みCSV出力がコメントアウトされ、類似度CSVだけを出力する。保存済みembedding CSVを作った当時のコードと同一とは断定できない。

## gen_fugw_inputdata.py の確認

対象：`/data1/replication_king_nelson/gen_fugw_inputdata.py`。

1. 上表の識別名→入力ファイルの対応を data_emb / data_dist で明示している。モデルをダウンロードするコードではない。
2. 特徴量は全indexファイルを処理する一方、現在の距離行列ループはInforma_index.csvだけに限定されている（82行）。この版を実行してもGWAScatalogの幾何行列は生成されない。
3. 行をisinで選択するため元データ順を保持し、列をtarget_index順で選択する。未ソートindexでは行列整列が崩れる可能性がある。現在の6 indexファイルは全て昇順・重複なしなので、このリスクが現状で発生しているとは確認されない。埋め込みの元行とtrait ID対応は別の確認が必要。
4. bgem3denseの幾何ファイルはdensescore.csv。trait_similarity_colbert.pyでは、prompt付き文の埋め込み @ 用語文の埋め込み.T から作っており、同じ表現の自己類似度ではない。保存コードどおりなら非対称になり得る。既存CSV全要素と実際に使用された行列の対称性は本調査では未検証。シミュレーションでは各集合内の自己類似度として生成するかを明記する必要がある。
5. 巨大な全体類似度CSVを繰り返し読み、フォルダ作成やID欠損・形状・対称性の明示検査がない。元スクリプトは変更・実行していない。

今後の比較では、確定したモデルID・revision・pooling・入力前処理・幾何行列規約をmanifestに保存する。未確認の設定を推定で既存結果へ付与しない。

2026-10-19：ユーザー指定によりmodernbertを比較から除外しclinicalmodernbertを保持。上表のmodernbert行は調査履歴。現行の実行対象はconfig/models.jsonにある8識別名。OpenAIの新規シミュレーション既定値はMeSHと同じtext-embedding-3-smallで、過去Informaのモデルが特定されたことを意味しない。
