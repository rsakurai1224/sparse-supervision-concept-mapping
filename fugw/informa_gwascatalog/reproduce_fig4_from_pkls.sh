# openai特徴で Fig.4 風を作る（左は loss_total）
python reproduce_fig4_from_pkls.py --root output20260210 --feat_model openai --outdir fig4_repro20260210 --log 1
python reproduce_fig4_from_pkls.py --root output20260211 --feat_model openai --outdir fig4_repro20260211 --log 1
python reproduce_fig4_from_pkls.py --root output20260316 --feat_model openai --outdir fig4_repro20260316
python reproduce_fig4_from_pkls.py --root output20260316 --feat_model bgem3dense --outdir fig4_repro20260316
python reproduce_fig4_from_pkls.py --root output20260316 --feat_model umlsbert --outdir fig4_repro20260316
python reproduce_fig4_from_pkls.py --root output20260415 --feat_model openai --outdir fig4_repro20260415

# 左パネルを loss_wass に変える
python reproduce_fig4_from_pkls.py --root output20260217 --feat_model openai --objective_key loss_wass --outdir fig4_repro20260217

# spread の推定をもう少し安定させたい（重い）
python reproduce_fig4_from_pkls.py --root fig4_repro20260217 --feat_model openai --q_pairs 512 --max_sources_for_spread 8000
