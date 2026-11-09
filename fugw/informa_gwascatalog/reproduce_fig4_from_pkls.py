#!/usr/bin/env python3
# reproduce_fig4_from_pkls.py
#
# Reproduce the *layout* of Fig.4 (Thual et al. arXiv:2206.09398) from your PKLs:
#   output/**/alpha*_rho*_eps*/GWAScatalog_*_to_DisGeNET_*.pkl
#
# Metrics implemented:
#   - left: objective (default loss_total; can switch to loss_wass/loss_gw/etc.)
#   - transported mass (%): 100 * sum(P)
#   - vertex displacement: average_j P_ij * d(i,j) / sum_j P_ij, then weighted average over i
#   - vertex spread: for each i, sample q pairs (j,k) from \tilde P_i, average d(j,k) on target,
#                   then weighted average over i
#
# NOTE:
# - Paper uses geodesic distances on cortical mesh. We approximate using Euclidean distances in
#   saved vertex_coords (unit differs from mm, but reproduces the hyperparam exploration figure shape).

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
from tqdm import tqdm


# ----------------------------
# Safe unpickle (ignore fugw objects if present)
# ----------------------------
class _DummyFUGW:
    pass


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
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
# Parse naming convention
# ----------------------------
DIR_RE = re.compile(
    r"alpha(?P<alpha>[-+0-9.eE]+)_rho(?P<rho>[-+0-9.eE]+)_eps(?P<eps>[-+0-9.eE]+)$"
)

# v5 naming comes from CSV basenames:
#   source_name = basename(feat_file_1).replace('.csv','')
#   target_name = basename(feat_file_2).replace('.csv','')
# so common outputs look like:
#   GWAScatalog_openai_features_to_DisGeNET_openai_features.pkl
# but we keep this flexible (some older runs omitted the *_features suffix).
def _pkl_name_regex_for_feat_loose(feat_model: str) -> re.Pattern:
    # Match any PKL whose source side starts with the requested feat_model,
    # and whose target side starts with the same feat_model.
    fm = re.escape(feat_model)
    return re.compile(rf"^GWAScatalog_{fm}.*_to_DisGeNET_{fm}.*\.pkl$")


def safe_float(x: str) -> float | None:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def fmt_sci(x: float) -> str:
    if not np.isfinite(x):
        return ""
    if abs(x) < 1e-2 or abs(x) >= 1e2:
        return f"{x:.0e}"
    return f"{x:g}"


# ----------------------------
# Metrics: displacement / spread (Euclidean in vertex_coords)
# ----------------------------
def _rowwise_weighted_mean_distance(
    src_coords: np.ndarray,
    tgt_coords: np.ndarray,
    P: np.ndarray,
    max_targets_per_row: int = 512,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float]:
    """
    Displacement proxy:
      For each source i: disp_i = sum_j P_ij * ||x_i - y_j|| / sum_j P_ij.
    Return:
      (weighted_mean_disp, transported_mass)
    Computation strategy:
      - If target count is huge, optionally subsample targets per row proportional to P_ij.
    """
    assert P.ndim == 2
    n, m = P.shape
    mass_i = P.sum(axis=1)  # (n,)
    total_mass = float(mass_i.sum())
    if total_mass <= 0 or not np.isfinite(total_mass):
        return float("nan"), 0.0

    if rng is None:
        rng = np.random.default_rng(0)

    disp_i = np.zeros(n, dtype=np.float64)

    for i in range(n):
        mi = mass_i[i]
        if mi <= 0:
            disp_i[i] = 0.0
            continue

        w = P[i]  # (m,)
        if m > max_targets_per_row:
            K = max_targets_per_row
            probs = w / mi
            idx = rng.choice(m, size=K, replace=True, p=probs)
            d = np.linalg.norm(tgt_coords[idx] - src_coords[i], axis=1)
            disp_i[i] = float(d.mean())
        else:
            d = np.linalg.norm(tgt_coords - src_coords[i], axis=1)  # (m,)
            disp_i[i] = float((w * d).sum() / mi)

    mean_disp = float((disp_i * mass_i).sum() / total_mass)
    return mean_disp, total_mass

'''
def _vertex_spread_proxy(
    tgt_coords: np.ndarray,
    P: np.ndarray,
    q_pairs: int = 128,
    max_sources: int | None = 4096,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Spread proxy (paper-style):
      For each source i, define \tilde P_i = P_i / sum(P_i).
      Sample q_pairs pairs (j,k) ~ \tilde P_i and average ||y_j - y_k||.
    Then average over i (weighted by source mass_i).

    To keep runtime sane on big graphs:
      - optionally subsample sources to max_sources weighted by mass_i.
    """
    assert P.ndim == 2
    n, m = P.shape
    mass_i = P.sum(axis=1)
    total_mass = mass_i.sum()
    if total_mass <= 0 or not np.isfinite(total_mass):
        return float("nan")

    if rng is None:
        rng = np.random.default_rng(0)

    if max_sources is not None and n > max_sources:
        probs_i = mass_i / total_mass
        src_idx = rng.choice(n, size=max_sources, replace=False, p=probs_i)
    else:
        src_idx = np.arange(n)

    spreads = []
    weights = []

    for i in src_idx:
        mi = mass_i[i]
        if mi <= 0:
            continue
        probs = P[i] / mi  # (m,)

        idx = rng.choice(m, size=2 * q_pairs, replace=True, p=probs)
        j = idx[:q_pairs]
        k = idx[q_pairs:]
        d = np.linalg.norm(tgt_coords[j] - tgt_coords[k], axis=1)
        spreads.append(float(d.mean()))
        weights.append(float(mi))

    if not spreads:
        return float("nan")

    spreads = np.asarray(spreads, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    return float((spreads * weights).sum() / weights.sum())
'''
def _vertex_spread_proxy(
    tgt_coords: np.ndarray,
    P: np.ndarray,
    q_pairs: int = 128,
    max_sources: int | None = 4096,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Spread proxy (paper-style):
      For each source i, define \tilde P_i = P_i / sum(P_i).
      Sample q_pairs pairs (j,k) ~ \tilde P_i and average ||y_j - y_k||.
    Then average over i (weighted by source mass_i).

    Robustness fixes:
      - Only sample sources with positive transported mass (mass_i > 0).
      - If number of non-zero sources < max_sources, shrink the sample size.
      - Avoid invalid probability vectors.
    """
    assert P.ndim == 2
    n, m = P.shape
    mass_i = P.sum(axis=1)  # (n,)
    total_mass = float(mass_i.sum())
    if total_mass <= 0 or not np.isfinite(total_mass):
        return float("nan")

    if rng is None:
        rng = np.random.default_rng(0)

    # --- consider only sources with positive mass
    nz = np.flatnonzero(mass_i > 0)
    if nz.size == 0:
        return float("nan")

    # probabilities only over non-zero-mass sources
    probs_nz = mass_i[nz].astype(np.float64)
    probs_sum = float(probs_nz.sum())
    if probs_sum <= 0 or not np.isfinite(probs_sum):
        return float("nan")
    probs_nz /= probs_sum

    # choose source indices (subsample if requested)
    if max_sources is not None and nz.size > max_sources:
        # sample without replacement among non-zero-mass sources
        src_idx = rng.choice(nz, size=max_sources, replace=False, p=probs_nz)
    else:
        # use all non-zero sources (or fewer than max_sources)
        src_idx = nz

    spreads = []
    weights = []

    for i in src_idx:
        mi = float(mass_i[i])
        if mi <= 0 or not np.isfinite(mi):
            continue

        row = P[i].astype(np.float64)
        row_sum = float(row.sum())
        if row_sum <= 0 or not np.isfinite(row_sum):
            continue

        probs = row / row_sum  # (m,)
        # numerical guard (rare, but protects against tiny negatives / NaNs)
        probs = np.clip(probs, 0.0, None)
        ps = float(probs.sum())
        if ps <= 0 or not np.isfinite(ps):
            continue
        probs /= ps

        # sample 2*q indices, pair them
        idx = rng.choice(m, size=2 * q_pairs, replace=True, p=probs)
        j = idx[:q_pairs]
        k = idx[q_pairs:]
        d = np.linalg.norm(tgt_coords[j] - tgt_coords[k], axis=1)

        spreads.append(float(d.mean()))
        weights.append(mi)

    if not spreads:
        return float("nan")

    spreads = np.asarray(spreads, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    ws = float(weights.sum())
    if ws <= 0 or not np.isfinite(ws):
        return float("nan")
    return float((spreads * weights).sum() / ws)


# ----------------------------
# Collect + compute
# ----------------------------
def collect_metrics(
    root: Path,
    feat_model: str,
    objective_key: str,
    q_pairs: int,
    max_sources_for_spread: int | None,
    max_targets_per_row: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    rows: List[Dict[str, Any]] = []

    # --- Find PKLs robustly (supports v5 naming with *_features suffix, and nested trait roots)
    name_re = _pkl_name_regex_for_feat_loose(feat_model)

    # Typical layout is: <root>/alpha*_rho*_eps*/<pkl>
    # fugw20260220.sh may add extra directory levels (e.g., per-trait subfolders),
    # so we scan recursively.
    for pkl in tqdm(sorted(root.rglob("*.pkl"))):
        if not name_re.match(pkl.name):
            continue

        # Extract alpha/rho/eps from the nearest parent directory that matches.
        alpha = rho = eps = None
        for parent in [pkl.parent] + list(pkl.parents):
            md = DIR_RE.search(parent.name)
            if md:
                alpha = safe_float(md.group("alpha"))
                rho = safe_float(md.group("rho"))
                eps = safe_float(md.group("eps"))
                break
        if alpha is None or rho is None or eps is None:
            continue

        obj = load_pkl_safe(pkl)
        if obj is None:
            # v5 stores a fugw mapping object; SafeUnpickler usually handles it.
            # But in case pickled classes don't match the environment, fallback.
            try:
                with pkl.open("rb") as f:
                    obj2 = pickle.load(f)
                obj = obj2 if isinstance(obj2, dict) else None
            except Exception:
                obj = None
        if obj is None:
            continue

        # v5 stores: pi, vertex_coords{source,target}
        # allow a few legacy aliases just in case.
        P = obj.get("pi", obj.get("P", obj.get("transport_plan", None)))
        vc = obj.get("vertex_coords", obj.get("coords", None))

        if P is None or vc is None:
            continue
        P = np.asarray(P, dtype=np.float64)

        src = vc.get("source", None)
        tgt = vc.get("target", None)
        if src is None or tgt is None:
            continue
        src = np.asarray(src, dtype=np.float64)
        tgt = np.asarray(tgt, dtype=np.float64)

        objective = obj.get(objective_key, np.nan)
        objective = float(objective) if np.isfinite(objective) else np.nan

        transported_mass_pct = float(P.sum() * 100.0)

        disp, _ = _rowwise_weighted_mean_distance(
            src, tgt, P, max_targets_per_row=max_targets_per_row, rng=rng
        )

        spr = _vertex_spread_proxy(
            tgt, P, q_pairs=q_pairs, max_sources=max_sources_for_spread, rng=rng
        )

        rows.append(
            dict(
                feat_model=feat_model,
                alpha=alpha,
                rho=rho,
                eps=eps,
                objective=objective,
                transported_mass_pct=transported_mass_pct,
                vertex_displacement=disp,
                vertex_spread=spr,
                pkl_path=str(pkl),
            )
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        for c in [
            "alpha",
            "rho",
            "eps",
            "objective",
            "transported_mass_pct",
            "vertex_displacement",
            "vertex_spread",
        ]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ----------------------------
# Plot: Fig.4 style grid
# ----------------------------
def annotate_grid(ax, mat: np.ndarray, fmt: str):
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8)


def heatmap_panel(
    ax, mat: np.ndarray, x_labels, y_labels, title: str, vmin=None, vmax=None
):
    im = ax.imshow(mat, origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(
        [fmt_sci(x) for x in x_labels], rotation=45, ha="right", fontsize=8
    )
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels([str(y) for y in y_labels], fontsize=8)
    ax.set_xlabel("ε", fontsize=9)
    ax.set_ylabel("α", fontsize=9)
    return im


def plot_fig4(df: pd.DataFrame, out_prefix: Path, feat_model: str, objective_key: str):
    if df.empty:
        raise SystemExit(
            "[ERROR] No rows collected. Check feat_model name and output directory."
        )

    rhos = sorted(df["rho"].dropna().unique().tolist())
    alphas = sorted(df["alpha"].dropna().unique().tolist())
    eps_vals = sorted(df["eps"].dropna().unique().tolist())

    panels = [
        ("objective", f"{objective_key} (proxy for correlation gain)", "{:.3g}"),
        ("transported_mass_pct", "Transported mass (%)", "{:.1f}"),
        ("vertex_displacement", "Vertex displacement (coord units)", "{:.2g}"),
        ("vertex_spread", "Vertex spread (coord units)", "{:.2g}"),
    ]

    nrows = len(panels)
    ncols = len(rhos)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.2 * ncols, 3.1 * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    for i, (key, title, numfmt) in enumerate(panels):
        vals = df[key].to_numpy(dtype=float)
        vmin = float(np.nanmin(vals)) if np.isfinite(vals).any() else None
        vmax = float(np.nanmax(vals)) if np.isfinite(vals).any() else None
        if vmin is not None and vmax is not None and vmin == vmax:
            vmin, vmax = None, None

        mappable = None
        for j, rho in enumerate(rhos):
            ax = axes[i, j]
            ss = df[df["rho"] == rho].copy()

            pv = ss.pivot_table(
                index="alpha", columns="eps", values=key, aggfunc="mean"
            )
            pv = pv.reindex(index=alphas, columns=eps_vals)
            mat = pv.to_numpy(dtype=float)

            im = heatmap_panel(
                ax,
                mat,
                x_labels=eps_vals,
                y_labels=alphas,
                title=f"{title}\nρ={fmt_sci(rho)}",
                vmin=vmin,
                vmax=vmax,
            )
            annotate_grid(ax, mat, numfmt)
            mappable = im if mappable is None else mappable

        if mappable is not None:
            cbar = fig.colorbar(
                mappable, ax=axes[i, :].ravel().tolist(), fraction=0.02, pad=0.02
            )
            cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        f"Fig.4-style hyperparameter exploration (from PKLs) | feat_model={feat_model}\n"
        f"Grid: α (rows) × ε (cols), blocks by ρ (columns). "
        f"Displacement/Spread use Euclidean distances in saved vertex_coords.",
        fontsize=12,
    )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=220)
    fig.savefig(out_prefix.with_suffix(".pdf"))
    plt.close(fig)


def plot_fig4_1(df: pd.DataFrame, out_prefix: Path, feat_model: str, objective_key: str):
    if df.empty:
        raise SystemExit(
            "[ERROR] No rows collected. Check feat_model name and output directory."
        )

    rhos = sorted(df["rho"].dropna().unique().tolist())
    alphas = sorted(df["alpha"].dropna().unique().tolist())
    eps_vals = sorted(df["eps"].dropna().unique().tolist())

    panels = [
        ("objective", f"{objective_key} (proxy for correlation gain) -- log", "{:.3g}"),
        ("transported_mass_pct", "Transported mass (%) -- log", "{:.1f}"),
        ("vertex_displacement", "Vertex displacement (coord units)", "{:.2g}"),
        ("vertex_spread", "Vertex spread (coord units)", "{:.2g}"),
    ]

    nrows = len(panels)
    ncols = len(rhos)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.2 * ncols, 3.1 * nrows),
        squeeze=False,
        constrained_layout=True,
    )

    for i, (key, title, numfmt) in enumerate(panels):
        vals = df[key].to_numpy(dtype=float)
        if key in ["objective", "transported_mass_pct"]:
            vals = np.log(vals)

        vmin = float(np.nanmin(vals)) if np.isfinite(vals).any() else None
        vmax = float(np.nanmax(vals)) if np.isfinite(vals).any() else None
        if vmin is not None and vmax is not None and vmin == vmax:
            vmin, vmax = None, None

        mappable = None
        for j, rho in enumerate(rhos):
            ax = axes[i, j]
            ss = df[df["rho"] == rho].copy()

            pv = ss.pivot_table(
                index="alpha", columns="eps", values=key, aggfunc="mean"
            )
            pv = pv.reindex(index=alphas, columns=eps_vals)
            mat = pv.to_numpy(dtype=float)

            im = heatmap_panel(
                ax,
                mat,
                x_labels=eps_vals,
                y_labels=alphas,
                title=f"{title}\nρ={fmt_sci(rho)}",
                vmin=vmin,
                vmax=vmax,
            )
            annotate_grid(ax, mat, numfmt)
            mappable = im if mappable is None else mappable

        if mappable is not None:
            cbar = fig.colorbar(
                mappable, ax=axes[i, :].ravel().tolist(), fraction=0.02, pad=0.02
            )
            cbar.ax.tick_params(labelsize=8)

    fig.suptitle(
        f"Fig.4-style hyperparameter exploration (from PKLs) | feat_model={feat_model}\n"
        f"Grid: α (rows) × ε (cols), blocks by ρ (columns). "
        f"Displacement/Spread use Euclidean distances in saved vertex_coords.",
        fontsize=12,
    )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=220)
    fig.savefig(out_prefix.with_suffix(".pdf"))
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=str,
        default="output",
        help="Root directory containing alpha*_rho*_eps* folders (may include trait subdirs).",
    )
    ap.add_argument(
        "--feat_model", type=str, required=True, help="e.g., openai / umlsbert / bgem3dense"
    )
    ap.add_argument(
        "--objective_key",
        type=str,
        default="loss_total",
        help="Which scalar to use in the left panel (loss_total/loss_wass/loss_gw/...)",
    )
    ap.add_argument("--outdir", type=str, default="fig4_repro", help="Output directory")
    ap.add_argument(
        "--q_pairs",
        type=int,
        default=128,
        help="Number of sampled pairs per source vertex for spread estimation (paper uses sampling).",
    )
    ap.add_argument(
        "--max_sources_for_spread",
        type=int,
        default=4096,
        help="Subsample source vertices for spread computation (speed). Set 0 for all.",
    )
    ap.add_argument(
        "--max_targets_per_row",
        type=int,
        default=512,
        help="Target samples per source row for displacement approximation when target is large.",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", type=int, default=0)
    args = ap.parse_args()

    max_sources = None if args.max_sources_for_spread == 0 else args.max_sources_for_spread

    df = collect_metrics(
        root=Path(args.root),
        feat_model=args.feat_model,
        objective_key=args.objective_key,
        q_pairs=args.q_pairs,
        max_sources_for_spread=max_sources,
        max_targets_per_row=args.max_targets_per_row,
        seed=args.seed,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df.to_csv(outdir / f"fig4_metrics_{args.feat_model}.csv", index=False)

    out_prefix = outdir / f"fig4_{args.feat_model}_{args.objective_key}"
    if args.log == 1:
        plot_fig4_1(df, out_prefix, args.feat_model, args.objective_key)
    else:
        plot_fig4(df, out_prefix, args.feat_model, args.objective_key)


    print(f"[OK] Saved: {out_prefix}.png/.pdf")
    print(f"[OK] Metrics CSV: {outdir / f'fig4_metrics_{args.feat_model}.csv'}")


if __name__ == "__main__":
    main()
