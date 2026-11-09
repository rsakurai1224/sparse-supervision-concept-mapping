# fugw_extract_1to1.py
import argparse
import pickle
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from pathlib import Path


def load_labels(path: str | None, n: int, sep: str = "\t", col: int = 1):
    """
    ラベルファイル（例: trait_list_dir のTSV）からラベルを読む。
    ない場合は "0..n-1" を返す。
    """
    if path is None:
        return [str(i) for i in range(n)]

    df = pd.read_csv(path, header=None, sep=sep)
    if col >= df.shape[1]:
        raise ValueError(f"label file has only {df.shape[1]} cols, but col={col} requested.")
    labels = df.iloc[:, col].astype(str).tolist()
    if len(labels) < n:
        raise ValueError(f"label file has {len(labels)} rows < n={n}.")
    return labels[:n]


def fugw_pi_to_1to1(pi: np.ndarray, method: str = "neglog", eps: float = 1e-12):
    """
    pi (n1, n2) から 1対1対応を抽出する。
    - method="neglog": cost = -log(pi) （推奨。確率的に自然でスケール頑健）
    - method="neg":    cost = -pi      （単純最大化）
    戻り値: (rows, cols, scores)
      rows[k] と cols[k] が対応、scores[k] は pi[row, col]
    """
    pi = np.asarray(pi, dtype=float)
    if pi.ndim != 2:
        raise ValueError("pi must be 2D array (n_source, n_target).")

    if method == "neglog":
        cost = -np.log(np.clip(pi, eps, None))
    elif method == "neg":
        cost = -pi
    else:
        raise ValueError("method must be 'neglog' or 'neg'.")

    # rectangular assignment OK: サイズが違っても min(n1,n2) 本の1対1が返る
    rows, cols = linear_sum_assignment(cost)
    scores = pi[rows, cols]
    return rows, cols, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True, help="fugw_cpu_v4.py が出力した results.pkl")
    ap.add_argument("--out_csv", required=True, help="1対1対応のCSV出力先")
    ap.add_argument("--src_labels", default=None, help="source 側ラベルTSV/CSV（任意）")
    ap.add_argument("--tgt_labels", default=None, help="target 側ラベルTSV/CSV（任意）")
    ap.add_argument("--label_sep", default="\t", help="ラベルファイルの区切り (default: tab)")
    ap.add_argument("--label_col", type=int, default=1, help="ラベルに使う列番号 (0始まり, default: 1)")
    ap.add_argument("--method", choices=["neglog", "neg"], default="neglog")
    ap.add_argument("--topk", type=int, default=0,
                    help="対応をpiスコア降順で上位k件だけ出す（0なら全部）")
    args = ap.parse_args()
    
    file_path = Path(args.pkl)
    if file_path.exists() == False:
        print(f"[ERROR] The path or file {file_path} doesn't exist.")
        return -1

    with open(args.pkl, "rb") as f:
        results = pickle.load(f)

    if "pi" not in results:
        raise KeyError("pkl must contain key 'pi'.")

    pi = results["pi"]
    m_scores = results["M_source"]
    c_scores = results["C_source"]
    n1, n2 = pi.shape

    rows, cols, scores = fugw_pi_to_1to1(pi, method=args.method)
    
    if (args.src_labels is None) or (args.tgt_labels is None):
        out = pd.DataFrame({
            "source_idx": rows,
            "source_label": rows,
            "target_idx": cols,
            "target_label": cols,
            "pi_score": scores,
            "m_source":m_scores,
            "c_source":c_scores,
        })
    else:    
        src_names = load_labels(args.src_labels, n1, sep=args.label_sep, col=args.label_col)
        tgt_names = load_labels(args.tgt_labels, n2, sep=args.label_sep, col=args.label_col)
        out = pd.DataFrame({
            "source_idx": rows,
            "source_label": [src_names[i] for i in rows],
            "target_idx": cols,
            "target_label": [tgt_names[j] for j in cols],
            "pi_score": scores,
            "m_source":m_scores,
            "c_source":c_scores,
        })

    # “最も可能性が高い”順に見たいことが多いので降順ソート
    out = out.sort_values("pi_score", ascending=False).reset_index(drop=True)

    if args.topk and args.topk > 0:
        out = out.head(args.topk)

    out.to_csv(args.out_csv, index=False)
    print(f"[OK] wrote {len(out)} pairs to: {args.out_csv}")
    print(f"[INFO] pi shape = ({n1}, {n2}), extracted pairs = {len(rows)}")
    
    return 0


if __name__ == "__main__":
    main()
