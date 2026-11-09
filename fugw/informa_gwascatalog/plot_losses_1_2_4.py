#!/usr/bin/env python3
# plot_losses_1_2_4.py

from __future__ import annotations

import argparse
import math
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------------------------
# Robust PKL loading (avoid fugw custom pickle issues)
# ----------------------------
class _DummyFUGW:
    pass


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Replace any fugw.* objects with dummy placeholders (we only need scalar losses)
        if module.startswith("fugw"):
            return _DummyFUGW
        return super().find_class(module, name)


def load_pkl_safe(p: Path) -> Dict[str, Any] | None:
    try:
        with p.open("rb") as f:
            obj = SafeUnpickler(f).load()
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


# ----------------------------
# Collect from output/*.pkl (if no CSV provided)
# ----------------------------
DIR_RE = re.compile(r"alpha(?P<alpha>[-+0-9.eE]+)_rho(?P<rho>\d+)_eps(?P<eps>[-+0-9.eE]+)$")
FILE_RE = re.compile(r"^GWAScatalog_(?P<feat>.+?)_to_DisGeNET_(?P=feat)\.pkl$")

LOSS_KEYS = ["loss_total", "loss_wass", "loss_gw", "loss_reg", "loss_marg1", "loss_marg2"]


def safe_float(x) -> float | None:
    try:
        v = float(x)
        if math.isfinite(v):
            return v
        return None
    except Exception:
        return None


def collect_losses_from_output(root: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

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

            obj = load_pkl_safe(pkl)
            row = dict(
                feat_model=feat_model,
                alpha=alpha,
                rho=rho,
                eps=eps,
                pkl_path=str(pkl),
            )

            if obj is None:
                row["status"] = "load_failed"
                for k in LOSS_KEYS:
                    row[k] = np.nan
            else:
                row["status"] = "ok"
                for k in LOSS_KEYS:
                    v = obj.get(k, None)
                    row[k] = float(v) if v is not None and np.isfinite(v) else np.nan

            rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["rho"] = pd.to_numeric(df["rho"], errors="coerce").astype("Int64")
        df["alpha"] = pd.to_numeric(df["alpha"], errors="coerce")
        df["eps"] = pd.to_numeric(df["eps"], errors="coerce")
        for k in LOSS_KEYS:
            if k in df.columns:
                df[k] = pd.to_numeric(df[k], errors="coerce")
    return df


def load_losses(csv_path: str | None, output_root: str) -> pd.DataFrame:
    if csv_path:
        df = pd.read_csv(csv_path)
    else:
        df = collect_losses_from_output(Path(output_root))

    # minimal sanity
    need_cols = {"feat_model", "alpha", "rho", "eps", "loss_total", "loss_wass", "loss_gw"}
    missing = [c for c in need_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"[ERROR] Missing columns: {missing}. Provide a compatible CSV or output directory.")

    if "status" in df.columns:
        df = df[df["status"].astype(str) == "ok"].copy()

    df = df.dropna(subset=["feat_model", "alpha", "rho", "eps"])
    return df


# ----------------------------
# Helpers
# ----------------------------
def _unique_sorted(vals):
    vals = [v for v in vals if pd.notna(v)]
    return sorted(set(vals))


def _format_eps(eps: float) -> str:
    # nicer label like 1e-4
    if eps == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(eps)))) if eps != 0 else 0
    if abs(eps) < 1e-2 or abs(eps) >= 1e2:
        return f"{eps:.0e}"
    return f"{eps:g}"


def pareto_front(points: np.ndarray) -> np.ndarray:
    """
    Compute Pareto front for minimization in 2D.
    points shape (n,2): columns [x,y]
    returns mask of nondominated points.
    """
    n = points.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        if not mask[i]:
            continue
        xi, yi = points[i]
        # dominated if exists j with xj<=xi and yj<=yi and (strict in at least one)
        dom = (points[:, 0] <= xi) & (points[:, 1] <= yi) & ((points[:, 0] < xi) | (points[:, 1] < yi))
        if np.any(dom):
            mask[i] = False
    return mask


# ----------------------------
# #1: Heatmap alpha x rho with min over eps
# ----------------------------
def plot_approach_1(df: pd.DataFrame, outpath: Path, loss_key: str = "loss_total"):
    """
    #1 (epsで潰さない版):
    One figure mosaic: rows=eps, cols=feat_model.
    Each panel: heatmap alpha x rho for loss_key.
    Shared colorbar across all panels to keep scale comparable.
    """
    feats = _unique_sorted(df["feat_model"].unique())
    eps_vals = _unique_sorted(df["eps"].unique())
    alphas = _unique_sorted(df["alpha"].unique())
    rhos = _unique_sorted(df["rho"].unique())

    nrows = len(eps_vals)
    ncols = len(feats)

    # Prepare global vmin/vmax for shared colorscale (recommended for comparisons)
    dff = df.dropna(subset=[loss_key, "alpha", "rho", "eps", "feat_model"]).copy()
    if dff.empty:
        print("[WARN] No usable rows for approach #1.")
        return
    vmin = float(np.nanmin(dff[loss_key].to_numpy()))
    vmax = float(np.nanmax(dff[loss_key].to_numpy()))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        # fallback
        vmin, vmax = None, None

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.8 * ncols, 3.8 * nrows),
        squeeze=False
    )

    # For shared colorbar: keep one "mappable"
    mappable = None

    alpha_to_i = {a: i for i, a in enumerate(alphas)}
    rho_to_j = {r: j for j, r in enumerate(rhos)}

    for i_eps, eps in enumerate(eps_vals):
        for j_feat, feat in enumerate(feats):
            ax = axes[i_eps, j_feat]
            sub = df[(df["feat_model"] == feat) & (df["eps"] == eps)].copy()

            # matrix alpha x rho
            mat = np.full((len(alphas), len(rhos)), np.nan, dtype=float)
            if not sub.empty:
                # if duplicates exist, take mean (or min). mean is safer for noise.
                pv = sub.pivot_table(index="alpha", columns="rho", values=loss_key, aggfunc="mean")
                pv = pv.reindex(index=alphas, columns=rhos)
                mat = pv.to_numpy(dtype=float)

            im = ax.imshow(mat, aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
            if mappable is None:
                mappable = im

            # Titles/labels
            if i_eps == 0:
                ax.set_title(f"feat_model={feat}")
            if j_feat == 0:
                ax.set_ylabel(f"eps={_format_eps(eps)}\nalpha")
            else:
                ax.set_ylabel("")

            ax.set_xlabel("rho" if i_eps == nrows - 1 else "")
            ax.set_xticks(np.arange(len(rhos)))
            ax.set_xticklabels([str(r) for r in rhos], rotation=45, ha="right", fontsize=8)
            ax.set_yticks(np.arange(len(alphas)))
            ax.set_yticklabels([str(a) for a in alphas], fontsize=8)

            # mark best point within this panel
            if np.isfinite(mat).any():
                best_idx = np.nanargmin(mat)
                bi, bj = np.unravel_index(best_idx, mat.shape)
                ax.scatter([bj], [bi], marker="*", s=120, edgecolors="k")

    # Shared colorbar
    if mappable is not None:
        cbar = fig.colorbar(mappable, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
        cbar.set_label(loss_key)

    fig.suptitle(f"#1 heatmaps by feat_model × eps (no eps collapse) | value={loss_key}", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


# ----------------------------
# #2: Scatter all conditions (x=log10(eps), y=loss_total)
#     color=feat_model, marker=rho, size=alpha
# ----------------------------
def plot_approach_2(df: pd.DataFrame, outpath: Path):
    feats = _unique_sorted(df["feat_model"].unique())
    rhos = _unique_sorted(df["rho"].unique())
    alphas = _unique_sorted(df["alpha"].unique())

    # marker map for up to ~10 rhos
    markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
    rho_marker = {r: markers[i % len(markers)] for i, r in enumerate(rhos)}

    # size map for alpha
    # keep sizes stable
    if len(alphas) == 1:
        alpha_size = {alphas[0]: 60}
    else:
        a_min, a_max = min(alphas), max(alphas)
        def scale(a):
            t = (a - a_min) / (a_max - a_min) if a_max != a_min else 0.5
            return 30 + 90 * t  # 30..120
        alpha_size = {a: scale(a) for a in alphas}

    fig, ax = plt.subplots(figsize=(8.2, 6.0))

    # plot per feat_model to get clean legend entries
    for feat in feats:
        sub_f = df[df["feat_model"] == feat].copy()
        for r in rhos:
            sub = sub_f[sub_f["rho"] == r].copy()
            if sub.empty:
                continue
            x = np.log10(sub["eps"].astype(float).to_numpy())
            y = sub["loss_total"].astype(float).to_numpy()
            s = np.array([alpha_size[a] for a in sub["alpha"].to_numpy()], dtype=float)

            ax.scatter(
                x, y,
                s=s,
                marker=rho_marker[r],
                alpha=0.55,
                label=f"{feat} | rho={r}",
            )

    ax.set_title("#2 all conditions: x=log10(eps), y=loss_total\ncolor=feat_model (via legend), marker=rho, size=alpha")
    ax.set_xlabel("log10(eps)")
    ax.set_ylabel("loss_total")
    ax.grid(True, linestyle="--", alpha=0.25)

    # make legend less insane: reduce duplicates by using one combined legend
    # (matplotlib will still be long; that's okay for saving)
    ax.legend(fontsize=7, ncol=2, frameon=True)

    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


# ----------------------------
# #4: Pareto plot (loss_wass vs loss_gw), color=feat_model, marker=eps, size=rho
#     plus Pareto front per feat_model
# ----------------------------
def plot_approach_4(df: pd.DataFrame, outpath: Path):
    feats = _unique_sorted(df["feat_model"].unique())
    eps_vals = _unique_sorted(df["eps"].unique())
    rhos = _unique_sorted(df["rho"].unique())

    # marker by eps
    markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
    eps_marker = {e: markers[i % len(markers)] for i, e in enumerate(eps_vals)}

    # size by rho
    r_min, r_max = min(rhos), max(rhos)
    def rscale(r):
        t = (r - r_min) / (r_max - r_min) if r_max != r_min else 0.5
        return 35 + 120 * t
    rho_size = {r: rscale(r) for r in rhos}

    fig, ax = plt.subplots(figsize=(7.8, 6.2))

    for feat in feats:
        sub_f = df[df["feat_model"] == feat].copy()
        # scatter points, grouped by eps for marker differences
        for e in eps_vals:
            sub = sub_f[sub_f["eps"] == e].copy()
            if sub.empty:
                continue
            x = sub["loss_wass"].astype(float).to_numpy()
            y = sub["loss_gw"].astype(float).to_numpy()
            s = np.array([rho_size[r] for r in sub["rho"].to_numpy()], dtype=float)
            ax.scatter(
                x, y,
                s=s,
                marker=eps_marker[e],
                alpha=0.55,
                label=f"{feat} | eps={_format_eps(e)}",
            )

        # Pareto front for this feat_model (over all eps/alpha/rho)
        pts = sub_f[["loss_wass", "loss_gw"]].dropna().to_numpy(dtype=float)
        if pts.shape[0] >= 2:
            mask = pareto_front(pts)
            front = pts[mask]
            # sort by x for a nicer line
            front = front[np.argsort(front[:, 0])]
            ax.plot(front[:, 0], front[:, 1], linewidth=2)

    ax.set_title("#4 Pareto: loss_wass vs loss_gw\ncolor=feat_model (via legend), marker=eps, size=rho + Pareto front lines")
    ax.set_xlabel("loss_wass (features)")
    ax.set_ylabel("loss_gw (geometry)")
    ax.grid(True, linestyle="--", alpha=0.25)

    ax.legend(fontsize=7, ncol=2, frameon=True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=220)
    plt.close(fig)


# ----------------------------
# main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default=None, help="Path to loss_summary.csv (if omitted, read from output/ PKLs)")
    ap.add_argument("--output_root", type=str, default="output", help="Root dir containing alpha*_rho*_eps* folders")
    ap.add_argument("--outdir", type=str, default="fig_1_2_4", help="Directory to save figures")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_losses(args.csv, args.output_root)

    # Save a cleaned CSV too (useful for reproducibility)
    clean_csv = outdir / "losses_clean.csv"
    df.to_csv(clean_csv, index=False)

    #plot_approach_1(df, outdir / "approach1_heatmap_min_over_eps.png")
    plot_approach_1(df, outdir / "approach1_mosaic_feat_by_eps.png", loss_key="loss_total")
    plot_approach_2(df, outdir / "approach2_scatter_all_conditions.png")
    plot_approach_4(df, outdir / "approach4_pareto_wass_vs_gw.png")

    print(f"[OK] Saved figures to: {outdir.resolve()}")
    print(f"[OK] Saved cleaned CSV to: {clean_csv.resolve()}")


if __name__ == "__main__":
    main()
