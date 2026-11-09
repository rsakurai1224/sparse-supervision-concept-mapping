# clinicalbert / umlsbertの代替取得

2026-10-19の再試行：Hugging Face SDK、curl、wgetのいずれも`huggingface.co`のDNS名前解決に失敗。プロキシは未設定。別の既知HFキャッシュにも対象2モデルの完全な重みは見つからなかった。モデルID・認証の妥当性をHTTP応答で確認できたわけではない。

ネット接続できる別環境で、同じモデルを取得して転送できる。モデルを置き換えたり、現在のネットワーク制限を迂回したりする処理は含まない。

```bash
# 接続できる環境で実行（huggingface_hubが必要）
python simulation/download_missing_models.py \
  --output-dir mesh_simulation_models --bundle mesh_simulation_models.tar.gz
```

`mesh_simulation_models.tar.gz`を実験ホストへ転送した後、リポジトリ直下で：

```bash
mkdir -p simulation/model_transfer
tar -xzf mesh_simulation_models.tar.gz -C simulation/model_transfer
bash simulation/run_pipeline.sh embed --models clinicalbert umlsbert \
  --hf-cache-dir "$PWD/simulation/model_transfer/hub" --local-files-only
```

コードはローカルでimportされる元のモデルIDを保持し、revisionと各ファイルのSHA256をmanifest.jsonへ記録する。archive内のsnapshotは通常ファイルで、元ホストのHF blob symlinkへ依存しない。

このスクリプトの構文とヘルプは確認済み。現在の環境からのモデル取得成功・bundle作成は未達である。ネットワークが使えるようになれば、同じホストでスクリプトを実行してよい。
