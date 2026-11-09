#!/usr/bin/env python3
# collect_plot_losses.py
"""
Collect per-condition FUGW losses from output/*.pkl and visualize.

Expected directory layout (from fugw_cpu_v4.py + fugw20260210.sh):
  output/alpha{a}_rho{r}_eps{e}/GWAScatalog_{feat}_to_DisGeNET_{feat}.pkl

This script will:
  1) walk root directory, read every matching .pkl
  2) extract condition parameters from folder/file name
  3) build a tidy CSV
  4) plot heatmaps: alpha x rho (value=loss), faceted by eps and feat_model
"""

from __future__ import annotations

import argparse
import math
import pickle
import re
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DIR_RE = re.compile(r"alpha(?P<alpha>[-+0-9.eE]+)_rho(?P<rho>\d+)_eps(?P<eps>[-+0-9.eE]+)$")
FILE_RE = re.compile(r"^GWAScatalog_(?P<feat>.+?)_to_DisGeNET_(?P=feat)\.pkl$")


LOSS_KEYS = [
    "loss_total",
    "loss_wass",
    "loss_gw",
    "loss_reg",
    "loss_marg1",
    "loss_marg2",
]


def safe_float(x) -> float | None:
    try:
        v = float(x)
        if math.isfinite(v):
            return v
        return None
    except Exception:
        return None

import pickle
from typing import Any, Dict
from pathlib import Path

class _DummyFUGW:
    """Placeholder for fugw objects so we can unpickle without fugw's custom logic."""
    pass

class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Anything from fugw.* is replaced with a dummy class (we don't need it for loss aggregation)
        if module.startswith("fugw"):
            return _DummyFUGW
        return super().find_class(module, name)

def load_pkl(p: Path) -> Dict[str, Any] | None:
    try:
        with p.open("rb") as f:
            obj = SafeUnpickler(f).load()
        if isinstance(obj, dict):
            return obj
        return None
    except Exception as e:
        print(p, e)
        return None

def collect_losses(root: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    # only look under alpha*_rho*_eps* directories
    for d in sorted(root.glob("alpha*_rho*_eps*")):
        if not d.is_dir():
            continue
        mdir = DIR_RE.search(d.name)
        if not mdir:
            continue

        alpha = safe_float(mdir.group("alpha"))
        rho = int(mdir.group("rho"))
        eps = safe_float(mdir.group("eps"))

        for pkl in sorted(d.glob("*.pkl")):
            mf = FILE_RE.match(pkl.name)
            if not mf:
                continue
            feat_model = mf.group("feat")

            obj = load_pkl(pkl)
            if obj is None:
                rows.append(
                    dict(
                        feat_model=feat_model,
                        alpha=alpha,
                        rho=rho,
                        eps=eps,
                        pkl_path=str(pkl),
                        status="load_failed",
                        **{k: np.nan for k in LOSS_KEYS},
                    )
                )
                continue

            row = dict(
                feat_model=feat_model,
                alpha=alpha,
                rho=rho,
                eps=eps,
                pkl_path=str(pkl),
                status="ok",
            )

            # loss values saved by fugw_cpu_v4.py
            for k in LOSS_KEYS:
                v = obj.get(k, None)
                row[k] = float(v) if v is not None and np.isfinite(v) else np.nan

            rows.append(row)

    df = pd.DataFrame(rows)
    # enforce types
    if not df.empty:
        df["rho"] = df["rho"].astype("Int64")
        df["alpha"] = pd.to_numeric(df["alpha"], errors="coerce")
        df["eps"] = pd.to_numeric(df["eps"], errors="coerce")
    return df


def _heatmap(ax, mat: np.ndarray, x_labels, y_labels, title: str, cbar_label: str):
    # mat shape: (len(y), len(x))
    im = ax.imshow(mat, aspect="auto", origin="lower")
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels([str(x) for x in x_labels], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels([str(y) for y in y_labels])
    ax.set_title(title)
    ax.set_xlabel("rho")
    ax.set_ylabel("alpha")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)


def plot_heatmaps(df: pd.DataFrame, outdir: Path, loss_key: str):
    """
    For each feat_model and eps, draw a heatmap with:
      y=alpha, x=rho, value=loss_key
    """
    outdir.mkdir(parents=True, exist_ok=True)

    dff = df[df["status"] == "ok"].copy()
    dff = dff.dropna(subset=["feat_model", "alpha", "rho", "eps"])
    if dff.empty:
        print("[WARN] No usable rows to plot.")
        return

    feat_models = sorted(dff["feat_model"].unique().tolist())
    eps_values = sorted(dff["eps"].unique().tolist())

    # consistent axis ordering
    alphas = sorted(dff["alpha"].unique().tolist())
    rhos = sorted(dff["rho"].unique().tolist())

    for feat in feat_models:
        for eps in eps_values:
            sub = dff[(dff["feat_model"] == feat) & (dff["eps"] == eps)]
            if sub.empty:
                continue

            pivot = sub.pivot_table(
                index="alpha", columns="rho", values=loss_key, aggfunc="mean"
            ).reindex(index=alphas, columns=rhos)

            mat = pivot.to_numpy(dtype=float)

            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            _heatmap(
                ax,
                mat,
                x_labels=rhos,
                y_labels=alphas,
                title=f"{loss_key} heatmap | feat_model={feat} | eps={eps}",
                cbar_label=loss_key,
            )
            fig.tight_layout()

            fname = f"heatmap_{loss_key}_feat-{feat}_eps-{eps}.png"
            fig.savefig(outdir / fname, dpi=200)
            plt.close(fig)


def plot_lines_vs_alpha(df: pd.DataFrame, outdir: Path, loss_key: str):
    """
    Optional: line plots of loss vs alpha, separated by rho, per feat_model and eps.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    dff = df[df["status"] == "ok"].copy()
    dff = dff.dropna(subset=["feat_model", "alpha", "rho", "eps"])
    if dff.empty:
        return

    feat_models = sorted(dff["feat_model"].unique().tolist())
    eps_values = sorted(dff["eps"].unique().tolist())
    rhos = sorted(dff["rho"].unique().tolist())

    for feat in feat_models:
        for eps in eps_values:
            sub = dff[(dff["feat_model"] == feat) & (dff["eps"] == eps)].copy()
            if sub.empty:
                continue

            fig, ax = plt.subplots(figsize=(7.5, 5.0))
            for r in rhos:
                s = sub[sub["rho"] == r].sort_values("alpha")
                if s.empty:
                    continue
                ax.plot(s["alpha"].to_numpy(), s[loss_key].to_numpy(), marker="o", label=f"rho={r}")

            ax.set_title(f"{loss_key} vs alpha | feat_model={feat} | eps={eps}")
            ax.set_xlabel("alpha")
            ax.set_ylabel(loss_key)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()

            fname = f"line_{loss_key}_vs-alpha_feat-{feat}_eps-{eps}.png"
            fig.savefig(outdir / fname, dpi=200)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="output", help="Root output directory (default: output)")
    ap.add_argument("--outdir", type=str, default="loss_plots", help="Directory to save plots/csv (default: loss_plots)")
    ap.add_argument("--csv", type=str, default="loss_summary.csv", help="CSV filename (saved under outdir)")
    #ap.add_argument("--plot_mode", choices=["heatmap", "lines", "both"], default="both")
    #ap.add_argument("--loss_keys", type=str, default="all",
    #                help="Comma-separated loss keys or 'all' (default: all). "
    #                     f"Available: {','.join(LOSS_KEYS)}")
    args = ap.parse_args()

    root = Path(args.root)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = collect_losses(root)
    if df.empty:
        print(f"[ERROR] No matching PKL files found under: {root.resolve()}")
        print("        Expected: output/alpha*_rho*_eps*/GWAScatalog_*_to_DisGeNET_*.pkl")
        return

    csv_path = outdir / args.csv
    df.to_csv(csv_path, index=False)
    print(f"[OK] Wrote CSV: {csv_path.resolve()}")
    print("[INFO] status counts:\n", df["status"].value_counts(dropna=False).to_string())
    '''
    if args.loss_keys.strip().lower() == "all":
        loss_keys = LOSS_KEYS
    else:
        loss_keys = [k.strip() for k in args.loss_keys.split(",") if k.strip()]
        unknown = [k for k in loss_keys if k not in LOSS_KEYS]
        if unknown:
            raise SystemExit(f"Unknown loss_keys: {unknown}. Available: {LOSS_KEYS}")

    for lk in loss_keys:
        if args.plot_mode in ("heatmap", "both"):
            plot_heatmaps(df, outdir, lk)
        if args.plot_mode in ("lines", "both"):
            plot_lines_vs_alpha(df, outdir, lk)

    print(f"[OK] Plots saved under: {outdir.resolve()}")
    '''
    

if __name__ == "__main__":
    main()
