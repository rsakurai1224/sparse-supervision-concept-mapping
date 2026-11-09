#!/usr/bin/env python3
"""
Plot line charts from output/M_C_distribution_fit_metrics.csv.

This version saves one PNG per metric. Each PNG contains epsilon-specific
subplots. Within each subplot, alpha is shown on the x-axis and all
patterns are plotted together as mean +/- SD lines.

This variant reads loss_total, loss_wass, loss_gw, loss_marg1, loss_marg2, and
loss_reg from PKL files and evaluates their contributions to the actual weighted
objective:

    loss_total = (
        alpha * loss_gw
        + (1 - alpha) * loss_wass
        + rho * (loss_marg1 + loss_marg2)
        + epsilon * loss_reg
    )

Both weighted absolute contributions and their fractions of the weighted sum
are plotted.

Default behavior
----------------
1. Read: output/M_C_distribution_fit_metrics.csv
2. Extract plot labels using RESULT_LABEL_MAP and/or pkl_filename.
3. For each selected metric:
   - Create one combined PNG containing one subplot per epsilon
       x-axis: alpha
       lines: pattern / custom result label
       band: mean +/- SD
       aggregation: mean/SD over rho and any duplicate rows within
                    each epsilon x alpha x plot_label group
4. Optionally also save separate PNG files for each epsilon.

Interpretation reminder
-----------------------
For most metrics, smaller is better. For low_low_rate_* metrics, larger is better.
For loss_total, smaller is usually better.

Customizing result labels
-------------------------
Edit RESULT_LABEL_MAP below to control how values in the CSV "result" column
are shown in plots.

Example:
    RESULT_LABEL_MAP = {
        "result1": "pattern0",
        "result2": "pattern1",
        "result3": "pattern2",
        "result4": "pattern3",
        "result5": "pattern4",
    }

If USE_RESULT_LABEL_MAP_FIRST = True, labels from RESULT_LABEL_MAP are used
before trying to extract pattern labels from pkl_filename.
"""

from __future__ import annotations

import argparse
import math
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DEFAULT_INPUT_CSV = "output/M_C_distribution_fit_metrics.csv"
DEFAULT_OUT_DIR = "figures/M_C_distribution_fit_metrics_by_epsilon_alpha_pattern_combined_with_loss_components"

# ============================================================
# Result label customization
# ============================================================
# Map CSV result-column values to labels used in legends and summary CSV.
# Change the right-hand side freely for your own names.
RESULT_LABEL_MAP = {
    "result1": "BCmodernbertST",
    "result2": "bgem3dense",
    "result3": "clinicalbert",
    "result4": "clinicalmodernbert",
    "result5": "modernbert",
    "result6": "modernbertST1",
    "result7": "modernbertST2",
    "result8": "openai",
    "result9": "umlsbert",
}

# If True, RESULT_LABEL_MAP has priority over pkl_filename pattern extraction.
# If False, pkl_filename pattern labels such as pattern0 are used first when available.
USE_RESULT_LABEL_MAP_FIRST = True

# Results to exclude from every plot, loss-component figure, and summary CSV.
EXCLUDE_RESULTS = {"result5"}


METRIC_FAMILIES = {
    "loss": [
        "loss_total",
        "loss_wass",
        "loss_gw",
        "loss_reg",
        "loss_marg1",
        "loss_marg2",
        "weighted_loss_wass",
        "weighted_loss_gw",
        "weighted_loss_marg1",
        "weighted_loss_marg2",
        "weighted_loss_reg",
        "weighted_loss_wass_fraction",
        "weighted_loss_gw_fraction",
        "weighted_loss_marg1_fraction",
        "weighted_loss_marg2_fraction",
        "weighted_loss_reg_fraction",
        "weighted_loss_sum",
        "loss_total_minus_weighted_sum",
    ],
    "composite_residual": [
        "median_log_sum",
        "mean_log_sum",
        "median_composite_robust",
        "q90_composite_robust",
        "q95_composite_robust",
    ],
    "pareto_frontier": [
        "pareto_front_ratio",
        "pareto_dominated_ratio",
        "robust_pareto_front_ratio_q99",
        "robust_pareto_dominated_ratio_q99",
    ],
    "low_low_concentration": [
        "low_low_rate_25_within_rank",
        "low_low_rate_10_within_rank",
        "low_low_rate_25_global",
        "low_low_rate_10_global",
    ],
    "tail_penalty": [
        "q90_log_sum_tail_penalty",
        "q95_log_sum_tail_penalty",
        "q99_log_sum_tail_penalty",
        "mean_top5pct_log_sum_tail_penalty",
        "q95_log_C",
        "q95_log_M",
        "q99_log_C",
        "q99_log_M",
    ],
    "entropy_concentration": [
        "hist2d_entropy",
        "hist2d_entropy_norm",
        "hist2d_weighted_entropy_score",
    ],
}

RECOMMENDED_METRICS = [
    "loss_total",
    "loss_wass",
    "loss_gw",
    "loss_reg",
    "loss_marg1",
    "loss_marg2",
    "weighted_loss_wass",
    "weighted_loss_gw",
    "weighted_loss_marg1",
    "weighted_loss_marg2",
    "weighted_loss_reg",
    "weighted_loss_wass_fraction",
    "weighted_loss_gw_fraction",
    "weighted_loss_marg1_fraction",
    "weighted_loss_marg2_fraction",
    "weighted_loss_reg_fraction",
    "weighted_loss_sum",
    "loss_total_minus_weighted_sum",
    "median_log_sum",
    "q95_log_sum_tail_penalty",
    "low_low_rate_25_global",
    "pareto_front_ratio",
    "hist2d_weighted_entropy_score",
]

LOW_LOW_METRICS = {
    "low_low_rate_25_within_rank",
    "low_low_rate_10_within_rank",
    "low_low_rate_25_global",
    "low_low_rate_10_global",
}

# Explicitly mark metrics where smaller values are expected to be better.
# This is mostly used for readability in the printed log and summary CSV.
SMALLER_IS_BETTER_METRICS = {
    "loss_total",
    "loss_wass",
    "loss_gw",
    "loss_reg",
    "loss_marg1",
    "loss_marg2",
}



LOSS_KEY_ALIASES = {
    "loss_total": ("loss_total", "total_loss"),
    "loss_wass": ("loss_wass",),
    "loss_gw": ("loss_gw",),
    "loss_reg": ("loss_reg",),
    "loss_marg1": ("loss_marg1",),
    "loss_marg2": ("loss_marg2",),
}


def _to_scalar(value):
    """Convert scalar/tensor/array/history-like values to one float."""
    if value is None:
        return np.nan
    try:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "numpy"):
            value = value.numpy()
    except Exception:
        pass

    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
    except Exception:
        try:
            return float(value)
        except Exception:
            return np.nan

    finite = arr[np.isfinite(arr)]
    return float(finite[-1]) if finite.size else np.nan


def _find_value(obj, aliases):
    """Find a loss value in a dict, nested dict, or object attributes."""
    if isinstance(obj, dict):
        for key in aliases:
            if key in obj:
                return obj[key]
        for value in obj.values():
            if isinstance(value, dict):
                found = _find_value(value, aliases)
                if found is not None:
                    return found
    for key in aliases:
        if hasattr(obj, key):
            return getattr(obj, key)
    return None


def format_condition_directory(alpha: float, rho: float, epsilon: float) -> str:
    """Create directory names such as alpha0.10_rho1_eps1e-04."""
    alpha_text = f"{float(alpha):.2f}"
    rho_value = float(rho)
    rho_text = str(int(rho_value)) if rho_value.is_integer() else f"{rho_value:g}"
    epsilon_text = f"{float(epsilon):.0e}"
    return f"alpha{alpha_text}_rho{rho_text}_eps{epsilon_text}"


def _parse_condition_directory(name: str):
    """Parse alpha/rho/epsilon from an existing condition directory name."""
    match = re.fullmatch(
        r"alpha(?P<alpha>[-+0-9.eE]+)_rho(?P<rho>[-+0-9.eE]+)_eps(?P<epsilon>[-+0-9.eE]+)",
        name,
    )
    if not match:
        return None
    try:
        return tuple(float(match.group(key)) for key in ("alpha", "rho", "epsilon"))
    except ValueError:
        return None


def resolve_pkl_path(
    raw_path: str,
    row: pd.Series,
    csv_path: Path,
    pkl_root: Path | None,
) -> Path:
    """Resolve a PKL path, including output/alpha..._rho..._eps.../filename.pkl."""
    raw = Path(str(raw_path)).expanduser()
    filename = raw.name

    roots = []
    if pkl_root is not None:
        roots.append(pkl_root)
    roots.append(csv_path.parent)
    roots.append(Path.cwd())
    # Preserve order while removing duplicate roots.
    roots = list(dict.fromkeys(root.expanduser() for root in roots))

    candidates = [raw]
    if not raw.is_absolute():
        candidates.extend(root / raw for root in roots)

    try:
        alpha = float(row["alpha"])
        rho = float(row["rho"])
        epsilon = float(row["epsilon"])
        condition_dir = format_condition_directory(alpha, rho, epsilon)
        candidates.extend(root / condition_dir / filename for root in roots)
    except (KeyError, TypeError, ValueError):
        alpha = rho = epsilon = None

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    # Robust fallback: locate files with the same basename and numerically match
    # the alpha/rho/epsilon encoded in their immediate parent directory.
    if alpha is not None:
        for root in roots:
            if not root.exists():
                continue
            for candidate in root.glob(f"alpha*_rho*_eps*/{filename}"):
                parsed = _parse_condition_directory(candidate.parent.name)
                if parsed is None:
                    continue
                found_alpha, found_rho, found_epsilon = parsed
                if (
                    np.isclose(found_alpha, alpha)
                    and np.isclose(found_rho, rho)
                    and np.isclose(found_epsilon, epsilon)
                ):
                    return candidate.resolve()

    # Return the most informative expected path for warning messages.
    if alpha is not None:
        return (roots[0] / format_condition_directory(alpha, rho, epsilon) / filename)
    return candidates[-1]

def add_loss_columns_from_pkl(df: pd.DataFrame, csv_path: Path, pkl_root: Path | None) -> pd.DataFrame:
    """Read all objective loss terms from each PKL when needed."""
    if "pkl_filename" not in df.columns:
        print("[Warning] pkl_filename is absent; PKL loss extraction was skipped.")
        return df

    out = df.copy()
    cache = {}
    missing_files = set()

    for idx, raw_path in out["pkl_filename"].items():
        pkl_path = resolve_pkl_path(raw_path, out.loc[idx], csv_path, pkl_root)
        cache_key = str(pkl_path)
        if cache_key not in cache:
            if not pkl_path.exists():
                missing_files.add(cache_key)
                cache[cache_key] = None
            else:
                try:
                    with pkl_path.open("rb") as fh:
                        cache[cache_key] = pickle.load(fh)
                except Exception as exc:
                    print(f"[Warning] Could not read {pkl_path}: {exc}")
                    cache[cache_key] = None
        obj = cache[cache_key]
        if obj is None:
            continue
        for output_col, aliases in LOSS_KEY_ALIASES.items():
            existing = out.at[idx, output_col] if output_col in out.columns else np.nan
            if pd.notna(existing):
                continue
            out.at[idx, output_col] = _to_scalar(_find_value(obj, aliases))

    if missing_files:
        print(f"[Warning] {len(missing_files)} PKL file(s) were not found. First examples:")
        for path in sorted(missing_files)[:5]:
            print(f"  - {path}")

    required_weight_cols = [
        "alpha", "rho", "epsilon", "loss_wass", "loss_gw",
        "loss_marg1", "loss_marg2", "loss_reg",
    ]
    if all(col in out.columns for col in required_weight_cols):
        for col in required_weight_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce")

        # Contributions to the actual optimization objective:
        # total_loss = alpha * loss_gw + (1 - alpha) * loss_wass
        #              + rho * (loss_marg1 + loss_marg2) + epsilon * loss_reg
        out["weighted_loss_gw"] = out["alpha"] * out["loss_gw"]
        out["weighted_loss_wass"] = (1.0 - out["alpha"]) * out["loss_wass"]
        out["weighted_loss_marg1"] = out["rho"] * out["loss_marg1"]
        out["weighted_loss_marg2"] = out["rho"] * out["loss_marg2"]
        out["weighted_loss_reg"] = out["epsilon"] * out["loss_reg"]

        weighted_cols = [
            "weighted_loss_wass",
            "weighted_loss_gw",
            "weighted_loss_marg1",
            "weighted_loss_marg2",
            "weighted_loss_reg",
        ]
        out["weighted_loss_sum"] = out[weighted_cols].sum(axis=1, min_count=len(weighted_cols))
        valid = out["weighted_loss_sum"].abs() > np.finfo(float).eps
        for col in weighted_cols:
            out[f"{col}_fraction"] = np.where(
                valid, out[col] / out["weighted_loss_sum"], np.nan
            )

        if "loss_total" in out.columns:
            out["loss_total"] = pd.to_numeric(out["loss_total"], errors="coerce")
            out["loss_total_minus_weighted_sum"] = (
                out["loss_total"] - out["weighted_loss_sum"]
            )
    else:
        missing = [col for col in required_weight_cols if col not in out.columns]
        print(
            "[Warning] Weighted loss contributions were not calculated because "
            f"these columns are missing: {missing}"
        )
    return out

def all_known_metrics() -> list[str]:
    metrics: list[str] = []
    for names in METRIC_FAMILIES.values():
        metrics.extend(names)
    return list(dict.fromkeys(metrics))


def metric_direction(metric: str) -> str:
    if metric in LOW_LOW_METRICS:
        return "larger_is_better"
    return "smaller_is_better"


def sanitize_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_")


def format_float_for_filename(value: float) -> str:
    text = f"{float(value):.12g}"
    return sanitize_filename(text.replace("-", "m").replace(".", "p"))


def extract_pattern_label(row: pd.Series) -> str:
    """
    Return plot label for each row.

    Priority:
    1. If USE_RESULT_LABEL_MAP_FIRST is True, use RESULT_LABEL_MAP[result]
    2. Extract pattern label from pkl_filename, e.g. pattern0
    3. Use RESULT_LABEL_MAP[result] if available
    4. Fall back to result value itself
    """
    result = str(row.get("result", ""))

    if USE_RESULT_LABEL_MAP_FIRST and result in RESULT_LABEL_MAP:
        return RESULT_LABEL_MAP[result]

    pkl = str(row.get("pkl_filename", ""))
    m = re.search(r"pattern(\d+)", pkl)
    if m:
        return f"pattern{m.group(1)}"

    if result in RESULT_LABEL_MAP:
        return RESULT_LABEL_MAP[result]

    m = re.search(r"result(\d+)", result)
    if m:
        return f"result{m.group(1)}"

    if result and result.lower() != "nan":
        return result

    return "pattern_unknown"


def pattern_sort_key(label: str) -> tuple[int, str]:
    m = re.search(r"(\d+)$", str(label))
    if m:
        return int(m.group(1)), str(label)
    return 10**9, str(label)


def choose_metrics(df: pd.DataFrame, requested: str | None) -> list[str]:
    numeric_cols = set(df.select_dtypes(include=[np.number]).columns)
    excluded = {
        "alpha",
        "rho",
        "epsilon",
        "n_valid",
        "n_pareto_front",
        "robust_n_pareto_front_q99",
    }

    if requested is None or requested == "recommended":
        metrics = [m for m in RECOMMENDED_METRICS if m in df.columns]
    elif requested == "all":
        metrics = [m for m in all_known_metrics() if m in df.columns]
    else:
        metrics = [m.strip() for m in requested.split(",") if m.strip()]
        missing = [m for m in metrics if m not in df.columns]
        if missing:
            raise ValueError(f"Requested metric columns not found in CSV: {missing}")

    metrics = [m for m in metrics if m in numeric_cols and m not in excluded]
    if not metrics:
        candidates = sorted(c for c in numeric_cols if c not in excluded)
        raise ValueError(
            "No metric columns were selected. Available numeric metric candidates are: "
            + ", ".join(candidates)
        )
    return metrics


def summarize_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    group_cols = ["epsilon", "alpha", "plot_label"]
    work = df[group_cols + [metric]].copy()
    work[metric] = pd.to_numeric(work[metric], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric])

    if work.empty:
        return pd.DataFrame(columns=group_cols + ["mean", "sd", "n"])

    out = (
        work.groupby(group_cols, dropna=False)[metric]
        .agg(mean="mean", sd="std", n="count")
        .reset_index()
    )
    out["sd"] = out["sd"].fillna(0.0)
    out["metric"] = metric
    out["direction"] = metric_direction(metric)
    return out


def add_mean_sd_line(
    ax: plt.Axes,
    x: np.ndarray,
    mean: np.ndarray,
    sd: np.ndarray,
    label: str,
    draw_band: bool = True,
):
    line, = ax.plot(x, mean, marker="o", linewidth=1.8, label=label)
    if draw_band:
        color = line.get_color()
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.18, linewidth=0)
    return line


def plot_one_epsilon_metric(
    summary: pd.DataFrame,
    metric: str,
    epsilon: float,
    out_path: Path,
    xscale: str = "linear",
    yscale: str = "linear",
    draw_band: bool = True,
):
    sub = summary[np.isclose(summary["epsilon"].astype(float), float(epsilon))].copy()
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    any_nonpositive_band = False

    labels = sorted(sub["plot_label"].astype(str).unique(), key=pattern_sort_key)
    for label in labels:
        sub_label = sub[sub["plot_label"].astype(str) == label].sort_values("alpha")
        x = sub_label["alpha"].astype(float).to_numpy()
        mean = sub_label["mean"].astype(float).to_numpy()
        sd = sub_label["sd"].astype(float).to_numpy()
        if len(x) == 0:
            continue
        if np.any(mean - sd <= 0):
            any_nonpositive_band = True
        add_mean_sd_line(ax, x, mean, sd, label=label, draw_band=draw_band)

    ax.set_xlabel("alpha")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric}\nepsilon={epsilon:g}")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(title="pattern", frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")

    if xscale == "log":
        positive_alpha = np.all(sub["alpha"].astype(float).to_numpy() > 0)
        if positive_alpha:
            ax.set_xscale("log")
        else:
            print(f"[Warning] Skip log x-scale for epsilon={epsilon:g}: alpha contains non-positive values.")

    if yscale == "log" and not any_nonpositive_band:
        ax.set_yscale("log")
    elif yscale == "log":
        print(f"[Warning] Skip log y-scale for {metric}, epsilon={epsilon:g}: mean - SD contains non-positive values.")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric_grid_by_epsilon(
    summary: pd.DataFrame,
    metric: str,
    out_path: Path,
    xscale: str = "linear",
    yscale: str = "linear",
    draw_band: bool = True,
):
    """Optional overview: one figure per metric with one panel per epsilon."""
    epsilons = sorted(summary["epsilon"].dropna().astype(float).unique())
    if not epsilons:
        return

    n_panels = len(epsilons)
    ncols = 2 if n_panels > 1 else 1
    nrows = int(math.ceil(n_panels / ncols))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(6.0 * ncols, 4.6 * nrows),
        squeeze=False,
        sharex=True,
        sharey=False,
    )

    handles = []
    legend_labels = []

    for ax, epsilon in zip(axes.ravel(), epsilons):
        sub = summary[np.isclose(summary["epsilon"].astype(float), float(epsilon))].copy()
        any_nonpositive = False
        if sub.empty:
            ax.axis("off")
            continue

        labels = sorted(sub["plot_label"].astype(str).unique(), key=pattern_sort_key)
        for label in labels:
            sub_label = sub[sub["plot_label"].astype(str) == label].sort_values("alpha")
            x = sub_label["alpha"].astype(float).to_numpy()
            mean = sub_label["mean"].astype(float).to_numpy()
            sd = sub_label["sd"].astype(float).to_numpy()
            if np.any(mean - sd <= 0):
                any_nonpositive = True
            line = add_mean_sd_line(ax, x, mean, sd, label=label, draw_band=draw_band)
            if label not in legend_labels:
                handles.append(line)
                legend_labels.append(label)

        ax.set_title(f"epsilon={epsilon:g}")
        ax.set_xlabel("alpha")
        ax.set_ylabel(metric)
        ax.grid(True, linestyle="--", alpha=0.3)

        if xscale == "log" and np.all(sub["alpha"].astype(float).to_numpy() > 0):
            ax.set_xscale("log")
        if yscale == "log" and not any_nonpositive:
            ax.set_yscale("log")

    for ax in axes.ravel()[n_panels:]:
        ax.axis("off")

    fig.suptitle(f"{metric}: pattern trends by alpha, split by epsilon", y=0.995)
    if handles:
        fig.legend(
            handles,
            legend_labels,
            title="pattern",
            frameon=False,
            loc="center left",
            bbox_to_anchor=(1.005, 0.5),
        )
    fig.tight_layout(rect=[0, 0, 0.88, 0.96])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)



def plot_loss_component_fraction_grids(df: pd.DataFrame, out_dir: Path, draw_band: bool = True):
    """Save one objective-weighted relative-composition figure per plot label."""
    fraction_cols = [
        "weighted_loss_wass_fraction",
        "weighted_loss_gw_fraction",
        "weighted_loss_marg1_fraction",
        "weighted_loss_marg2_fraction",
        "weighted_loss_reg_fraction",
    ]
    if not all(col in df.columns for col in fraction_cols):
        return

    component_labels = {
        "weighted_loss_wass_fraction": "(1-alpha) * Wasserstein",
        "weighted_loss_gw_fraction": "alpha * GW",
        "weighted_loss_marg1_fraction": "rho * Marginal 1",
        "weighted_loss_marg2_fraction": "rho * Marginal 2",
        "weighted_loss_reg_fraction": "epsilon * Regularization",
    }
    share_dir = out_dir / "loss_component_relative_composition"
    share_dir.mkdir(parents=True, exist_ok=True)

    for plot_label in sorted(df["plot_label"].astype(str).unique(), key=pattern_sort_key):
        label_df = df[df["plot_label"].astype(str) == plot_label].copy()
        epsilons = sorted(label_df["epsilon"].dropna().astype(float).unique())
        if not epsilons:
            continue
        ncols = 2 if len(epsilons) > 1 else 1
        nrows = int(math.ceil(len(epsilons) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(6.2*ncols, 4.6*nrows), squeeze=False, sharey=True)
        handles, legend_labels = [], []

        for ax, epsilon in zip(axes.ravel(), epsilons):
            eps_df = label_df[np.isclose(label_df["epsilon"].astype(float), epsilon)]
            for metric in fraction_cols:
                work = eps_df[["alpha", metric]].copy()
                work[metric] = pd.to_numeric(work[metric], errors="coerce")
                summary = work.dropna().groupby("alpha")[metric].agg(mean="mean", sd="std").reset_index()
                if summary.empty:
                    continue
                summary["sd"] = summary["sd"].fillna(0.0)
                x = summary["alpha"].to_numpy(float)
                mean = summary["mean"].to_numpy(float)
                sd = summary["sd"].to_numpy(float)
                line = add_mean_sd_line(ax, x, mean, sd, component_labels[metric], draw_band)
                if component_labels[metric] not in legend_labels:
                    handles.append(line); legend_labels.append(component_labels[metric])
            ax.set_title(f"epsilon={epsilon:g}")
            ax.set_xlabel("alpha")
            ax.set_ylabel("fraction of weighted objective")
            ax.set_ylim(0, 1)
            ax.grid(True, linestyle="--", alpha=0.3)

        for ax in axes.ravel()[len(epsilons):]:
            ax.axis("off")
        fig.suptitle(f"Weighted objective composition: {plot_label}", y=0.995)
        if handles:
            fig.legend(handles, legend_labels, title="component", frameon=False, loc="center left", bbox_to_anchor=(1.005, 0.5))
        fig.tight_layout(rect=[0, 0, 0.86, 0.96])
        out_path = share_dir / f"{sanitize_filename(plot_label)}_weighted_loss_component_fractions.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot mean +/- SD line graphs from M_C_distribution_fit_metrics.csv. "
            "One PNG is saved per metric with epsilon-specific subplots; alpha is the x-axis and patterns are lines. "
            "If loss_total exists in the CSV, it can be plotted like other metrics."
        )
    )
    parser.add_argument("--input", default=DEFAULT_INPUT_CSV, help="Input metrics CSV path.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output figure directory.")
    parser.add_argument(
        "--pkl-root",
        default=None,
        help=("Root containing alpha*_rho*_eps* directories. "
              "Default: the input CSV parent directory, e.g. output."),
    )
    parser.add_argument(
        "--no-read-pkl",
        action="store_true",
        help="Do not read loss values from PKL files; use CSV columns only.",
    )
    parser.add_argument(
        "--metrics",
        default="recommended",
        help=(
            "Metric columns to plot. Use 'recommended', 'all', or a comma-separated list. "
            "Default: recommended. The default includes loss_total when present."
        ),
    )
    parser.add_argument(
        "--xscale",
        default="linear",
        choices=["linear", "log"],
        help="X-axis scale for alpha. Default: linear.",
    )
    parser.add_argument(
        "--yscale",
        default="linear",
        choices=["linear", "log"],
        help="Y-axis scale. Log is skipped when mean-SD is non-positive.",
    )
    parser.add_argument(
        "--no-sd-band",
        action="store_true",
        help="Plot mean lines only without the +/- SD band.",
    )
    parser.add_argument(
        "--save-individual-epsilon",
        action="store_true",
        help="Also save separate PNG files for each epsilon in addition to the combined PNG.",
    )
    args = parser.parse_args()

    input_csv = Path(args.input)
    out_dir = Path(args.out_dir)
    combined_dir = out_dir / "combined_epsilon_panels"
    per_metric_dir = out_dir / "individual_epsilon"
    combined_dir.mkdir(parents=True, exist_ok=True)
    if args.save_individual_epsilon:
        per_metric_dir.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    from model_policy import exclude_duplicate_model
    df = exclude_duplicate_model(df)

    # Exclude selected result groups before any PKL loading, aggregation, or plotting.
    if EXCLUDE_RESULTS and "result" in df.columns:
        result_text = df["result"].astype(str)
        exclude_mask = result_text.isin(EXCLUDE_RESULTS)
        n_excluded = int(exclude_mask.sum())
        if n_excluded:
            print(
                f"[Info] Excluding {n_excluded} row(s) for result(s): "
                + ", ".join(sorted(EXCLUDE_RESULTS))
            )
            df = df.loc[~exclude_mask].copy()
    elif EXCLUDE_RESULTS:
        print("[Warning] EXCLUDE_RESULTS is set, but the CSV has no result column.")

    if not args.no_read_pkl:
        pkl_root = Path(args.pkl_root).expanduser() if args.pkl_root else None
        df = add_loss_columns_from_pkl(df, input_csv, pkl_root)
    required = {"alpha", "epsilon"}
    missing_required = sorted(required - set(df.columns))
    if missing_required:
        raise ValueError(f"Input CSV is missing required columns: {missing_required}")

    if "plot_label" not in df.columns:
        df["plot_label"] = df.apply(extract_pattern_label, axis=1)

    for col in ["alpha", "epsilon"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["alpha", "epsilon"])

    metrics = choose_metrics(df, args.metrics)
    plot_loss_component_fraction_grids(df, out_dir, draw_band=not args.no_sd_band)
    print("[Info] Plotting metrics:")
    for m in metrics:
        print(f"  - {m} ({metric_direction(m)})")

    all_summaries = []
    epsilons = sorted(df["epsilon"].astype(float).unique())
    draw_band = not args.no_sd_band

    for metric in metrics:
        summary = summarize_metric(df, metric)
        if summary.empty:
            print(f"[Warning] No valid values for metric: {metric}")
            continue

        all_summaries.append(summary)
        plot_metric_grid_by_epsilon(
            summary=summary,
            metric=metric,
            out_path=combined_dir / f"{sanitize_filename(metric)}_epsilon_panels_patterns_by_alpha_mean_sd.png",
            xscale=args.xscale,
            yscale=args.yscale,
            draw_band=draw_band,
        )

        if args.save_individual_epsilon:
            metric_dir = per_metric_dir / sanitize_filename(metric)
            metric_dir.mkdir(parents=True, exist_ok=True)
            for epsilon in epsilons:
                epsilon_name = format_float_for_filename(epsilon)
                out_path = metric_dir / f"{sanitize_filename(metric)}_epsilon{epsilon_name}_patterns_by_alpha_mean_sd.png"
                plot_one_epsilon_metric(
                    summary=summary,
                    metric=metric,
                    epsilon=epsilon,
                    out_path=out_path,
                    xscale=args.xscale,
                    yscale=args.yscale,
                    draw_band=draw_band,
                )

    if all_summaries:
        summary_all = pd.concat(all_summaries, ignore_index=True)
        summary_all.to_csv(out_dir / "summary_by_epsilon_alpha_pattern_mean_sd.csv", index=False)

    print(f"[Done] Figures saved to: {out_dir}")


if __name__ == "__main__":
    main()
