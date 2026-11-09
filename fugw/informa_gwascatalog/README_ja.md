# Informa–GWAS Catalogの解析

現行の確率評価は、MeSHと条件を揃えた [MESH_STYLE_ANALYSIS.md](MESH_STYLE_ANALYSIS.md) を参照してください。

```bash
PYTHON_BIN=/home/user/miniconda3/envs/gda-bipartite-310/bin/python \
  bash run_mesh_style_analysis.sh --n-jobs 16
```

旧確率評価の結果は `probability_backup_latest.json` に記載された場所へ移動しました。旧READMEとコードのコピーもそのバックアップ内にあります。FUGWの生出力・LLM判定入力・損失/C/M分布診断は元の場所に残しています。


2026-10-19更新：重複識別名modernbertを除外しclinicalmodernbertを保持。現行8モデルの再集計はmesh_style_analysis/report/summary_ja.md、退避先はmodel_exclusion_latest.jsonを参照。過去ログは履歴として保持。
