# 既存パイプラインとの対応（2026-10-19）

## モデル取得・推論

参照した元コードは変更していない。

- `/data1/replication_king_nelson/embeddings/trait_similarity_sentencebert_batched.py`：SentenceTransformerのencode、L2正規化、同じモデルIDを使用。
- `trait_similarity_modernbert_batched.py`、`trait_similarity_umlsbert_batched.py`：最終4層を平均し、paddingを除くmean pooling。新コードはAutoModelで同じbase hidden statesを取得し、MLM headの不要な語彙logitを生成しない。
- `trait_similarity_colbert.py`：FlagEmbedding BGEM3FlagModel、dense_vecs。CPUなのでMeSHの既存FP32設定を使用。
- `/data1/replication_king_nelson/mesh/embed_mesh.py`：OpenAI(text-embedding-3-small)、dimensions=1536、encoding_format=float、応答index照合、max_retries=6、timeout=180、L2正規化、文章単位SQLite再開。
- `fugw/informa_gwascatalog/medical_relation_cli/batch_openai_cli.py`：認証は同じく環境変数OPENAI_API_KEY。ソース内から認証情報を取得する方式ではない。

元traitパイプラインには小文字化と`unspecified `除去があるが、今回のMeSH実験は既存MeSHパイプラインに合わせて原文を保持し、全モデルで同一文章を使用する。旧BGE traitのcross-prompt幾何行列は再現せず、各集合内の自己類似度を使う。既存trait実験の完全再現と、新しい条件統制実験は区別する。

## 実際に見つかった重みキャッシュ

- `/data1/huggingface/hubhub`：BCmodernbertST、clinicalmodernbert、modernbertST1、modernbertST2の完全なsnapshot。
- `/media/NAS/cache/huggingface/hub`：BGE-M3の必要な重み・tokenizer。
- 同じBGE revisionでも`/data1/huggingface/hubhub`側は重みなし。ダウンロード未完了マニフェストがあっても、必要なローカルsnapshotの実ファイルを検査して読み込む。
- 未取得モデルの新規ダウンロード先は書込み可能な`simulation/cache/huggingface/hub`。

ローカルPython3.10の既存推論パッケージに欠けていた純Python依存は、既存Python3.12から`simulation/vendor`へ限定コピーして補った。native拡張はコピーせず、元の環境や共有キャッシュは変更していない。出典はvendor/README.md。

## 既存計算の再利用

- OpenAI：同じ設定と完全一致文章の1,284件を既存MeSH SQLiteからコピー。残る685文章はAPI呼出しが必要。
- BGE-M3：同じrevision、FP32、L2正規化、instructionなしを確認。1,284文章のtoken長は最大242で、新旧両方の上限内（512/8192）。既存cacheを再利用し、残りだけを新規推論。
- 出典は各`embeddings/<model>/cache_imports.json`。これは新規API呼出しの成功を意味しない。

## 実行状況と再開

`logs/`、`local_execution_status.json`、`results_by_model_convergence/`を参照。

現在の環境ではHugging Face/APIホストの名前解決が失敗し、OPENAI_API_KEYも未設定。clinicalbert/UMLSBertの取得とOpenAIの残文章は未完了。失敗を記録したログを保持し、未完了モデルを完了モデルとして扱わない。

ネットワークと認証が設定された環境で、同じパイプラインをモデル単位に再開できる：

```bash
bash simulation/run_all_models.sh
```

稼働中の同一モデルの処理と同時実行しない。モデル別の設定・埋め込みが同じなら評価チェックポイントを再利用する。

## CPU計算の停止条件

最初の固定反復（BCD10/UOT1000）による一部出力を`results_by_model/`へ保持し、主実行は`results_by_model_convergence/`へ分離。主実行の反復上限は同じで、tol_uot=1e-6、tol_bcd=1e-8、tol_loss=1e-8を追加した。設定は各config.jsonに保存する。1つの同一表現条件では元の固定反復と割当が一致し、輸送値の最大絶対差は約4.2e-9だった（logs/solver_tolerance_check.log）。これは全条件の最適性を証明するものではない。
