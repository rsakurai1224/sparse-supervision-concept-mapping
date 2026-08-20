#!/usr/bin/env python3
"""
Plot residual diagnostics from FUGW result PKL files and export label-free
M_source/C_source distribution-fit metrics.

Modification in this version
----------------------------
1. Extracts ``loss_total`` from each *.pkl file and writes it as a metric column
   named ``loss_total`` in output/M_C_distribution_fit_metrics.csv.
2. Colors plot points by the ``relation`` column in the corresponding
   ``*_llmjudge_openai.csv`` file, instead of coloring only rows where
   source_label == target_label.
3. Does not write the legacy ``*_1.png`` output. Instead, it writes
   additional figures where only ``yes`` or only ``related`` points are
   highlighted.

Expected relation CSV
---------------------
For a PKL file such as:

    Informa_openai_features_to_GWAScatalog_openai_features.pkl

this script first looks for:

    Informa_openai_features_to_GWAScatalog_openai_features_llmjudge_openai.csv

in the same directory. If that file is not found, it falls back to the original
CSV only for node labels, and all points are colored as ``missing``.
"""

from __future__ import annotations

import os
import pickle
import re
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype


# ============================================================
# Parameters
# ============================================================

ALPHA_VALUES = [0.10, 0.50, 0.90]
RHO_VALUES = [0.1, 1.0, 10, 50]
EPSILON_VALUES = [1e-05, 1e-04, 1e-03, 1e-02]

OUTPUT_DIR = "output"
FIGURE_DIR = "figures"

# Edit these names to match the PKL files you want to compare.
# The first file becomes result1, the second result2, etc.
PKL_FILENAMES = [
    "Informa_BCmodernbertST_features_to_GWAScatalog_BCmodernbertST_features.pkl",
    "Informa_bgem3dense_features_to_GWAScatalog_bgem3dense_features.pkl",
    "Informa_clinicalbert_features_to_GWAScatalog_clinicalbert_features.pkl",
    "Informa_clinicalmodernbert_features_to_GWAScatalog_clinicalmodernbert_features.pkl",
    "Informa_modernbert_features_to_GWAScatalog_modernbert_features.pkl",
    "Informa_modernbertST1_features_to_GWAScatalog_modernbertST1_features.pkl",
    "Informa_modernbertST2_features_to_GWAScatalog_modernbertST2_features.pkl",
    "Informa_openai_features_to_GWAScatalog_openai_features.pkl",
    "Informa_umlsbert_features_to_GWAScatalog_umlsbert_features.pkl",
]

# Fixed display order and colors for LLM judge labels.
#RELATION_ORDER = ["yes", "possibly", "no", "missing"]
RELATION_ORDER = ["yes", "related", "no", "missing"]
RELATION_COLORS = {
    "yes": "red",
    #"possibly": "orange",
    "related": "orange",
    "no": "blue",
    "missing": "lightgray",
}

# Additional one-relation highlight plots.
# Background points are drawn in light gray; only the selected relation is colored.
#SINGLE_RELATION_HIGHLIGHTS = ["yes", "possibly", "no"]
SINGLE_RELATION_HIGHLIGHTS = ["yes", "related", "no"]


def _to_scalar_float(value: Any, default: float = np.nan) -> float:
    """
    Convert a scalar-like object to float.

    Handles Python scalars, NumPy scalars, one-element lists/arrays, and
    torch tensors without requiring torch as an import dependency here.
    If a non-scalar array-like object is provided, the mean of finite values
    is returned as a conservative scalar summary.
    """
    if value is None:
        return default

    try:
        # torch.Tensor and similar objects often support detach/cpu/numpy.
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()

        arr = np.asarray(value, dtype=float)
        if arr.size == 0:
            return default
        if arr.size == 1:
            out = float(arr.ravel()[0])
        else:
            finite = arr[np.isfinite(arr)]
            out = float(np.mean(finite)) if finite.size > 0 else default
        return out if np.isfinite(out) else default
    except Exception:
        try:
            out = float(value)
            return out if np.isfinite(out) else default
        except Exception:
            return default


def _normalize_relation(value: Any) -> str:
    #"""Normalize relation values to yes / possibly / no / missing."""
    """Normalize relation values to yes / related / no / missing."""
    if pd.isna(value):
        return "missing"
    s = str(value).strip().lower()
    #if s in {"yes", "possibly", "no"}:
    #    return s
    if s in {"yes", "related", "no"}:
        return s
    #if s in {"possible", "maybe", "partial", "related"}:
    #    return "possibly"
    if s in {"possible", "possibly", "maybe", "partial"}:
        return "related"
    if s in {"", "nan", "none", "null"}:
        return "missing"
    return "missing"


def _fit_length(values, n: int, fill_value):
    """Pad or truncate a list so it has length n."""
    values = list(values)
    if len(values) >= n:
        return values[:n]
    return values + [fill_value] * (n - len(values))


def _relation_to_codes(relation_labels):
    relation_labels = [_normalize_relation(x) for x in relation_labels]
    relation_to_code = {label: i for i, label in enumerate(RELATION_ORDER)}
    codes = np.array([relation_to_code.get(x, relation_to_code["missing"]) for x in relation_labels], dtype=int)
    return relation_labels, codes


def _find_llmjudge_openai_csv(base_csv_path: Path) -> Path:
    """Return expected *_llmjudge_openai.csv path for an original pair CSV."""
    return base_csv_path.with_name(f"{base_csv_path.stem}_llmjudge_openai.csv")


def _read_node_and_relation_labels(base_csv_path: Path, n_nodes: int):
    """
    Read node labels and relation labels for plotting.

    Priority:
      1. Use <base>_llmjudge_openai.csv when present and it contains relation.
      2. Fall back to <base>.csv for node labels only; relation is missing.
      3. Fall back to numeric node labels; relation is missing.
    """
    llmjudge_csv_path = _find_llmjudge_openai_csv(base_csv_path)

    if llmjudge_csv_path.exists():
        pairs = pd.read_csv(llmjudge_csv_path)
        if "relation" not in pairs.columns:
            print(f"[Warning] relation column not found in {llmjudge_csv_path}. Using missing labels.")
            relation_labels = ["missing"] * len(pairs)
        else:
            relation_labels = [_normalize_relation(v) for v in pairs["relation"].tolist()]

        sort_col = "source_idx" if "source_idx" in pairs.columns else pairs.columns[0]
        pairs_sorted = pairs.assign(_relation_for_plot=relation_labels).sort_values(by=sort_col).reset_index(drop=True)

        if "source_label" in pairs_sorted.columns:
            node_labels = pairs_sorted["source_label"].astype(str).tolist()
        elif len(pairs_sorted.columns) > 1:
            node_labels = pairs_sorted.iloc[:, 1].astype(str).tolist()
        else:
            node_labels = [str(i) for i in range(len(pairs_sorted))]

        relation_labels = pairs_sorted["_relation_for_plot"].tolist()
        node_labels = _fit_length(node_labels, n_nodes, "")
        relation_labels = _fit_length(relation_labels, n_nodes, "missing")
        print(f"[Info] Loaded relation labels from {llmjudge_csv_path}")
        return node_labels, relation_labels

    if base_csv_path.exists():
        pairs = pd.read_csv(base_csv_path)
        sort_col = "source_idx" if "source_idx" in pairs.columns else pairs.columns[0]
        pairs_sorted = pairs.sort_values(by=sort_col).reset_index(drop=True)

        if "source_label" in pairs_sorted.columns:
            node_labels = pairs_sorted["source_label"].astype(str).tolist()
        elif len(pairs_sorted.columns) > 1:
            node_labels = pairs_sorted.iloc[:, 1].astype(str).tolist()
        else:
            node_labels = [str(i) for i in range(len(pairs_sorted))]

        node_labels = _fit_length(node_labels, n_nodes, "")
        relation_labels = ["missing"] * n_nodes
        print(f"[Warning] {llmjudge_csv_path} not found. Using missing relation labels.")
        return node_labels, relation_labels

    print(f"[Warning] Neither {llmjudge_csv_path} nor {base_csv_path} was found. Using numeric labels.")
    return [str(i) for i in range(n_nodes)], ["missing"] * n_nodes


def plot_structural_vs_mass(
    C: np.ndarray,
    M: np.ndarray,
    node_labels: list[str] | None = None,
    color_labels: list[str] | list[int] | np.ndarray | None = None,
    highlight_indices: list[int] | None = None,
    log_scale: bool = True,
    title: str = "Node-wise structural distortion vs mass mismatch",
    out_dir: str | os.PathLike | None = None,
    alpha: float = 0.35,
):
    """Visualize node-wise structural contribution versus mass mismatch."""
    C = np.asarray(C, dtype=float)
    M = np.asarray(M, dtype=float)

    assert C.shape == M.shape
    n = C.shape[0]

    if node_labels is None:
        node_labels = [str(i) for i in range(n)]

    assert 0 <= alpha <= 1, "alpha must be between 0 and 1"

    if log_scale:
        C_min = C.min()
        M_min = M.min()
        C_shift = C - C_min + 1e-8 if C_min <= 0 else C
        M_shift = M - M_min + 1e-8 if M_min <= 0 else M
        x = np.log1p(C_shift)
        y = np.log1p(M_shift)
        xlabel = "log1p(structural contribution (shifted))"
        ylabel = "log1p(mass mismatch (shifted))"
    else:
        x = C
        y = M
        xlabel = "structural contribution"
        ylabel = "mass mismatch"

    fig, ax = plt.subplots(figsize=(6, 5))

    if color_labels is not None:
        if len(color_labels) != n:
            color_labels = _fit_length(color_labels, n, "missing")
        relation_labels, codes = _relation_to_codes(color_labels)
        cmap = mcolors.ListedColormap([RELATION_COLORS[x] for x in RELATION_ORDER])
        norm = mcolors.BoundaryNorm(
            boundaries=np.arange(-0.5, len(RELATION_ORDER) + 0.5, 1.0),
            ncolors=len(RELATION_ORDER),
        )
        sc = ax.scatter(x, y, c=codes, cmap=cmap, norm=norm, alpha=alpha)
        cbar = fig.colorbar(sc, ax=ax, ticks=np.arange(len(RELATION_ORDER)))
        cbar.set_ticklabels(RELATION_ORDER)
        cbar.set_label("LLM judge relation")
    else:
        ax.scatter(x, y, alpha=alpha)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    if highlight_indices is not None and len(highlight_indices) > 0:
        for idx in highlight_indices:
            if 0 <= idx < n:
                ax.annotate(
                    node_labels[idx],
                    (x[idx], y[idx]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=8,
                )

    ax.margins(0.05)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    if out_dir is not None:
        plt.savefig(out_dir)
        plt.close(fig)
    return fig, ax


def plot_structural_vs_mass_single_relation(
    C: np.ndarray,
    M: np.ndarray,
    relation_to_highlight: str,
    node_labels: list[str] | None = None,
    color_labels: list[str] | list[int] | np.ndarray | None = None,
    highlight_indices: list[int] | None = None,
    log_scale: bool = True,
    title: str = "Node-wise structural distortion vs mass mismatch",
    out_dir: str | os.PathLike | None = None,
    alpha_background: float = 0.18,
    alpha_highlight: float = 0.75,
):
    """
    Visualize C/M while coloring only one selected LLM-judge relation.

    All non-selected points are shown as a light-gray background. This is useful
    when dense all-relation plots make it hard to see where yes-only or
    possibly-only pairs are located.
    """
    relation_to_highlight = _normalize_relation(relation_to_highlight)
    if relation_to_highlight not in RELATION_COLORS or relation_to_highlight == "missing":
        raise ValueError(
            #"relation_to_highlight must be one of: yes, possibly, no. "
            "relation_to_highlight must be one of: yes, related, no. "
            f"Got: {relation_to_highlight}"
        )

    C = np.asarray(C, dtype=float)
    M = np.asarray(M, dtype=float)

    assert C.shape == M.shape
    n = C.shape[0]

    if node_labels is None:
        node_labels = [str(i) for i in range(n)]

    if log_scale:
        C_min = C.min()
        M_min = M.min()
        C_shift = C - C_min + 1e-8 if C_min <= 0 else C
        M_shift = M - M_min + 1e-8 if M_min <= 0 else M
        x = np.log1p(C_shift)
        y = np.log1p(M_shift)
        xlabel = "log1p(structural contribution (shifted))"
        ylabel = "log1p(mass mismatch (shifted))"
    else:
        x = C
        y = M
        xlabel = "structural contribution"
        ylabel = "mass mismatch"

    fig, ax = plt.subplots(figsize=(6, 5))

    if color_labels is None:
        relation_labels = np.asarray(["missing"] * n, dtype=object)
    else:
        if len(color_labels) != n:
            color_labels = _fit_length(color_labels, n, "missing")
        relation_labels, _ = _relation_to_codes(color_labels)
        relation_labels = np.asarray(relation_labels, dtype=object)

    selected = relation_labels == relation_to_highlight
    background = ~selected

    if np.any(background):
        ax.scatter(
            x[background],
            y[background],
            color="lightgray",
            alpha=alpha_background,
            label="other / missing",
        )

    if np.any(selected):
        ax.scatter(
            x[selected],
            y[selected],
            color=RELATION_COLORS[relation_to_highlight],
            alpha=alpha_highlight,
            label=relation_to_highlight,
        )
    else:
        print(f"[Info] No {relation_to_highlight} points found for {out_dir}")

    ax.legend(title="Highlighted relation")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title + f"\nHighlight: {relation_to_highlight}")

    # Annotate only top-k points whose relation is highlighted.
    if highlight_indices is not None and len(highlight_indices) > 0:
        for idx in highlight_indices:
            if 0 <= idx < n and selected[idx]:
                ax.annotate(
                    node_labels[idx],
                    (x[idx], y[idx]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=8,
                )

    ax.margins(0.05)
    ax.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    if out_dir is not None:
        plt.savefig(out_dir)
        plt.close(fig)
    return fig, ax

def parse_params_from_dirname(dirname: str) -> dict[str, float]:
    pattern = (
        r"alpha(?P<alpha>[-+0-9.eE]+)"
        r"_rho(?P<rho>[-+0-9.eE]+)"
        r"_eps(?P<epsilon>[-+0-9.eE]+)"
    )
    match = re.fullmatch(pattern, dirname)
    if match is None:
        raise ValueError(
            f"Cannot parse parameters from directory name: {dirname}. "
            "Expected format: alpha0.50_rho0.1_eps1e-04"
        )
    return {
        "alpha": float(match.group("alpha")),
        "rho": float(match.group("rho")),
        "epsilon": float(match.group("epsilon")),
    }


def _key(alpha, rho, epsilon):
    return (round(float(alpha), 12), round(float(rho), 12), round(float(epsilon), 12))


def make_full_parameter_grid(alpha_values, rho_values, epsilon_values):
    records = []
    for epsilon in epsilon_values:
        for rho in rho_values:
            for alpha in alpha_values:
                records.append({"alpha": alpha, "rho": rho, "epsilon": epsilon})
    return pd.DataFrame(records)


def _clean_C_M(C, M):
    """Return finite paired C_source and M_source values as 1D float arrays."""
    C = np.asarray(C, dtype=float).ravel()
    M = np.asarray(M, dtype=float).ravel()
    if C.shape != M.shape:
        raise ValueError(f"C_source and M_source must have the same shape: {C.shape} vs {M.shape}")
    valid = np.isfinite(C) & np.isfinite(M)
    return C[valid], M[valid], int(valid.sum())


def _safe_quantile(x, q):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.quantile(x, q))


def _safe_mean(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.mean(x))


def _shifted_log1p(x):
    """log1p transform after shifting only when non-positive values are present."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    x_min = np.nanmin(x)
    x_shift = x - x_min + 1e-8 if x_min <= 0 else x
    return np.log1p(x_shift)


def _robust_z(x):
    """Robust z-score using median and IQR."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    med = np.nanmedian(x)
    q25, q75 = np.nanquantile(x, [0.25, 0.75])
    iqr = q75 - q25
    if not np.isfinite(iqr) or iqr == 0:
        return np.zeros_like(x, dtype=float)
    return (x - med) / iqr


def _rank_percentile(x):
    """Rank percentile in [0, 1]. Smaller original values get smaller percentiles."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return x
    if n == 1:
        return np.array([0.0])
    return (pd.Series(x).rank(method="average").to_numpy(dtype=float) - 1.0) / (n - 1.0)


def _pareto_front_ratio(C, M):
    """Pareto front ratio for minimizing both C and M."""
    C = np.asarray(C, dtype=float)
    M = np.asarray(M, dtype=float)
    n = C.size
    if n == 0:
        return np.nan, np.nan, 0

    order = np.lexsort((M, C))
    non_dominated = np.zeros(n, dtype=bool)
    best_m = np.inf
    for idx in order:
        if M[idx] < best_m:
            non_dominated[idx] = True
            best_m = M[idx]

    n_front = int(non_dominated.sum())
    front_ratio = n_front / n
    dominated_ratio = 1.0 - front_ratio
    return float(front_ratio), float(dominated_ratio), n_front


def _hist2d_entropy(C, M, c_edges, m_edges):
    """Two-dimensional histogram entropy using fixed global bin edges."""
    if len(C) == 0:
        return np.nan, np.nan, np.nan

    hist, _, _ = np.histogram2d(C, M, bins=[c_edges, m_edges])
    total = hist.sum()
    if total <= 0:
        return np.nan, np.nan, np.nan

    p = hist.ravel() / total
    p = p[p > 0]
    entropy = float(-np.sum(p * np.log(p)))
    max_entropy = float(np.log((len(c_edges) - 1) * (len(m_edges) - 1)))
    entropy_norm = entropy / max_entropy if max_entropy > 0 else np.nan

    c_mid = 0.5 * (c_edges[:-1] + c_edges[1:])
    m_mid = 0.5 * (m_edges[:-1] + m_edges[1:])
    cc, mm = np.meshgrid(c_mid, m_mid, indexing="ij")
    c_range = c_edges[-1] - c_edges[0]
    m_range = m_edges[-1] - m_edges[0]
    if c_range <= 0 or m_range <= 0:
        center_distance = np.nan
    else:
        cc_norm = (cc - c_edges[0]) / c_range
        mm_norm = (mm - m_edges[0]) / m_range
        dist = np.sqrt(cc_norm ** 2 + mm_norm ** 2)
        center_distance = float(np.sum((hist / total) * dist))

    weighted_entropy_score = (
        entropy_norm + center_distance
        if np.isfinite(entropy_norm) and np.isfinite(center_distance)
        else np.nan
    )
    return entropy, entropy_norm, weighted_entropy_score


def _compute_distribution_fit_metrics(
    C_source,
    M_source,
    global_thresholds=None,
    global_bins=None,
):
    """
    Compute label-free metrics for the joint distribution of C_source and M_source.

    Direction used here:
      C_source: smaller is better
      M_source: smaller is better
    """
    C, M, n_valid = _clean_C_M(C_source, M_source)

    record = {"n_valid": n_valid}
    if n_valid == 0:
        return record

    log_C = _shifted_log1p(C)
    log_M = _shifted_log1p(M)
    log_sum = log_C + log_M

    composite_robust = _robust_z(log_C) + _robust_z(log_M)
    record.update({
        "median_log_C": _safe_quantile(log_C, 0.50),
        "median_log_M": _safe_quantile(log_M, 0.50),
        "median_log_sum": _safe_quantile(log_sum, 0.50),
        "mean_log_sum": _safe_mean(log_sum),
        "median_composite_robust": _safe_quantile(composite_robust, 0.50),
        "q90_composite_robust": _safe_quantile(composite_robust, 0.90),
        "q95_composite_robust": _safe_quantile(composite_robust, 0.95),
    })

    pareto_front_ratio, pareto_dominated_ratio, n_pareto_front = _pareto_front_ratio(log_C, log_M)
    record.update({
        "pareto_front_ratio": pareto_front_ratio,
        "pareto_dominated_ratio": pareto_dominated_ratio,
        "n_pareto_front": n_pareto_front,
    })

    if n_valid >= 10:
        cutoff = np.quantile(log_sum, 0.99)
        keep = log_sum <= cutoff
        r_front, r_dom, r_nfront = _pareto_front_ratio(log_C[keep], log_M[keep])
    else:
        r_front, r_dom, r_nfront = np.nan, np.nan, 0
    record.update({
        "robust_pareto_front_ratio_q99": r_front,
        "robust_pareto_dominated_ratio_q99": r_dom,
        "robust_n_pareto_front_q99": r_nfront,
    })

    c_rank = _rank_percentile(log_C)
    m_rank = _rank_percentile(log_M)
    record.update({
        "low_low_rate_25_within_rank": float(np.mean((c_rank <= 0.25) & (m_rank <= 0.25))),
        "low_low_rate_10_within_rank": float(np.mean((c_rank <= 0.10) & (m_rank <= 0.10))),
    })

    if global_thresholds is not None:
        c25 = global_thresholds.get("log_C_q25", np.nan)
        m25 = global_thresholds.get("log_M_q25", np.nan)
        c10 = global_thresholds.get("log_C_q10", np.nan)
        m10 = global_thresholds.get("log_M_q10", np.nan)
        record.update({
            "low_low_rate_25_global": float(np.mean((log_C <= c25) & (log_M <= m25))),
            "low_low_rate_10_global": float(np.mean((log_C <= c10) & (log_M <= m10))),
        })
    else:
        record.update({
            "low_low_rate_25_global": np.nan,
            "low_low_rate_10_global": np.nan,
        })

    record.update({
        "q90_log_C": _safe_quantile(log_C, 0.90),
        "q90_log_M": _safe_quantile(log_M, 0.90),
        "q95_log_C": _safe_quantile(log_C, 0.95),
        "q95_log_M": _safe_quantile(log_M, 0.95),
        "q99_log_C": _safe_quantile(log_C, 0.99),
        "q99_log_M": _safe_quantile(log_M, 0.99),
        "q90_log_sum_tail_penalty": _safe_quantile(log_sum, 0.90),
        "q95_log_sum_tail_penalty": _safe_quantile(log_sum, 0.95),
        "q99_log_sum_tail_penalty": _safe_quantile(log_sum, 0.99),
        "mean_top5pct_log_sum_tail_penalty": _safe_mean(log_sum[log_sum >= np.quantile(log_sum, 0.95)])
        if n_valid >= 20 else np.nan,
    })

    if global_bins is not None:
        entropy, entropy_norm, weighted_entropy_score = _hist2d_entropy(
            log_C,
            log_M,
            global_bins["log_C_edges"],
            global_bins["log_M_edges"],
        )
    else:
        c_edges = np.linspace(np.min(log_C), np.max(log_C), 31)
        m_edges = np.linspace(np.min(log_M), np.max(log_M), 31)
        if np.unique(c_edges).size < 2 or np.unique(m_edges).size < 2:
            entropy, entropy_norm, weighted_entropy_score = np.nan, np.nan, np.nan
        else:
            entropy, entropy_norm, weighted_entropy_score = _hist2d_entropy(log_C, log_M, c_edges, m_edges)

    record.update({
        "hist2d_entropy": entropy,
        "hist2d_entropy_norm": entropy_norm,
        "hist2d_weighted_entropy_score": weighted_entropy_score,
    })

    return record


def _build_global_metric_references(base_df, param_dir_map, pkl_filenames, n_bins=30):
    """Build global thresholds and histogram bins from all available PKL files."""
    all_log_C = []
    all_log_M = []

    for _, row in base_df.iterrows():
        param_key = _key(row["alpha"], row["rho"], row["epsilon"])
        param_dir = param_dir_map.get(param_key)
        if param_dir is None:
            continue

        for pkl_filename in pkl_filenames:
            pkl_path = param_dir / pkl_filename
            if not pkl_path.exists():
                continue
            try:
                with pkl_path.open("rb") as f:
                    obj = pickle.load(f)
                C_source = obj.get("C_source", None)
                M_source = obj.get("M_source", None)
                if C_source is None or M_source is None:
                    continue
                C, M, n_valid = _clean_C_M(C_source, M_source)
                if n_valid == 0:
                    continue
                all_log_C.append(_shifted_log1p(C))
                all_log_M.append(_shifted_log1p(M))
            except Exception as exc:
                print(f"[Warning] Failed to read metrics reference from {pkl_path}: {type(exc).__name__}: {exc}")

    if not all_log_C or not all_log_M:
        return None, None

    all_log_C = np.concatenate(all_log_C)
    all_log_M = np.concatenate(all_log_M)

    thresholds = {
        "log_C_q10": _safe_quantile(all_log_C, 0.10),
        "log_M_q10": _safe_quantile(all_log_M, 0.10),
        "log_C_q25": _safe_quantile(all_log_C, 0.25),
        "log_M_q25": _safe_quantile(all_log_M, 0.25),
    }

    c_min, c_max = np.quantile(all_log_C, [0.001, 0.999])
    m_min, m_max = np.quantile(all_log_M, [0.001, 0.999])
    if c_min == c_max:
        c_min, c_max = float(np.min(all_log_C)), float(np.max(all_log_C) + 1e-12)
    if m_min == m_max:
        m_min, m_max = float(np.min(all_log_M)), float(np.max(all_log_M) + 1e-12)

    bins = {
        "log_C_edges": np.linspace(c_min, c_max, n_bins + 1),
        "log_M_edges": np.linspace(m_min, m_max, n_bins + 1),
    }
    return thresholds, bins


def load_results_from_output(
    output_dir=OUTPUT_DIR,
    pkl_filenames=PKL_FILENAMES,
    alpha_values=ALPHA_VALUES,
    rho_values=RHO_VALUES,
    epsilon_values=EPSILON_VALUES,
    source_name="feat1",
    target_name="feat2",
    metrics_output_filename="M_C_distribution_fit_metrics.csv",
):
    """Load output/alpha*_rho*_eps*/<pkl_filename> and export metric CSV."""

    output_dir = Path(output_dir)
    if not output_dir.exists():
        print(f"[Warning] {output_dir} does not exist. All results are NaN.")
        return -1

    param_dir_map = {}
    for param_dir in sorted(path for path in output_dir.iterdir() if path.is_dir()):
        try:
            params = parse_params_from_dirname(param_dir.name)
        except ValueError as exc:
            print(f"[Warning] Skipping directory: {param_dir}")
            print(f"          {exc}")
            continue

        param_key = _key(params["alpha"], params["rho"], params["epsilon"])
        if param_key in param_dir_map:
            raise ValueError(
                "Duplicate parameter directory detected:\n"
                f"  {param_dir_map[param_key]}\n"
                f"  {param_dir}"
            )
        param_dir_map[param_key] = param_dir

    base_df = make_full_parameter_grid(alpha_values, rho_values, epsilon_values)
    global_thresholds, global_bins = _build_global_metric_references(
        base_df=base_df,
        param_dir_map=param_dir_map,
        pkl_filenames=pkl_filenames,
    )
    metric_records = []

    for _, row in base_df.iterrows():
        param_key = _key(row["alpha"], row["rho"], row["epsilon"])
        param_dir = param_dir_map.get(param_key)

        if param_dir is None:
            print(
                "[Warning] Missing parameter directory. Filling with NaN: "
                f"alpha={row['alpha']:g}, rho={row['rho']:g}, epsilon={row['epsilon']:g}"
            )
            continue

        for i, pkl_filename in enumerate(pkl_filenames, start=1):
            pkl_path = param_dir / pkl_filename
            if not pkl_path.exists():
                print(f"[Warning] Missing File. Filling with NaN: {pkl_path}")
                continue

            try:
                with pkl_path.open("rb") as f:
                    obj = pickle.load(f)

                C_source = obj.get("C_source", None)
                M_source = obj.get("M_source", None)
                loss_total = _to_scalar_float(obj.get("loss_total", np.nan))

                if C_source is None or M_source is None:
                    raise ValueError("C_source or M_source is missing in the pkl file")

                metric_values = _compute_distribution_fit_metrics(
                    C_source=C_source,
                    M_source=M_source,
                    global_thresholds=global_thresholds,
                    global_bins=global_bins,
                )

                metric_records.append({
                    "alpha": row["alpha"],
                    "rho": row["rho"],
                    "epsilon": row["epsilon"],
                    "result": f"result{i}",
                    "pkl_filename": pkl_filename,
                    "loss_total": loss_total,
                    **metric_values,
                })

                C_source = np.asarray(C_source, dtype=float).ravel()
                M_source = np.asarray(M_source, dtype=float).ravel()
                n_nodes = len(C_source)

                topk_c = np.argsort(C_source)[-10:]
                topk_m = np.argsort(M_source)[-10:]
                topk = np.unique(np.concatenate((topk_c, topk_m)))

                csv_path = param_dir / pkl_filename.replace(".pkl", ".csv")
                node_labels, color_labels = _read_node_and_relation_labels(csv_path, n_nodes=n_nodes)

                title = "\nSource[" + source_name + "] -> Target[" + target_name + "]"
                fig_file = pkl_filename.replace(".pkl", "") + "_distortion_vs_mismatch_source_nodes_log.png"
                fig_path = os.path.join(param_dir, fig_file)
                plot_structural_vs_mass(
                    C_source,
                    M_source,
                    node_labels=node_labels,
                    color_labels=color_labels,
                    highlight_indices=topk.tolist(),
                    log_scale=True,
                    title=title,
                    out_dir=fig_path,
                )

                title = "\nSource[" + source_name + "] -> Target[" + target_name + "]"
                fig_file = pkl_filename.replace(".pkl", "") + "_distortion_vs_mismatch_source_nodes.png"
                fig_path = os.path.join(param_dir, fig_file)
                plot_structural_vs_mass(
                    C_source,
                    M_source,
                    node_labels=node_labels,
                    color_labels=color_labels,
                    highlight_indices=topk.tolist(),
                    log_scale=False,
                    title=title,
                    out_dir=fig_path,
                )

                for relation_to_highlight in SINGLE_RELATION_HIGHLIGHTS:
                    title = "\nSource[" + source_name + "] -> Target[" + target_name + "]"
                    fig_file = (
                        pkl_filename.replace(".pkl", "")
                        + f"_distortion_vs_mismatch_source_nodes_highlight_{relation_to_highlight}.png"
                    )
                    fig_path = os.path.join(param_dir, fig_file)
                    plot_structural_vs_mass_single_relation(
                        C_source,
                        M_source,
                        relation_to_highlight=relation_to_highlight,
                        node_labels=node_labels,
                        color_labels=color_labels,
                        highlight_indices=topk.tolist(),
                        log_scale=False,
                        title=title,
                        out_dir=fig_path,
                    )

            except Exception as exc:
                print(f"[Warning] Failed to plot from {pkl_path}. Filling with NaN.")
                print(f"          {type(exc).__name__}: {exc}")

    if metric_records:
        metrics_df = pd.DataFrame(metric_records)
        metrics_path = output_dir / metrics_output_filename
        metrics_df.to_csv(metrics_path, index=False)
        print(f"[Info] Saved M_source-C_source distribution fit metrics: {metrics_path}")
        print("[Info] Included loss_total column extracted from each PKL file.")
        print("[Info] Plot colors are based on relation in *_llmjudge_openai.csv.")
        print("[Info] Legacy *_1.png files are no longer generated.")
        #print("[Info] Additional highlight plots are generated for yes and possibly only.")
        print("[Info] Additional highlight plots are generated for yes and related only.")
    else:
        print("[Warning] No distribution fit metric records were generated.")

    return 0


if __name__ == "__main__":
    load_results_from_output()
