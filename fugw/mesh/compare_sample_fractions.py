#!/usr/bin/env python3
"""Compare training fractions of ALL rows on a fixed, disjoint evaluation set.

The evaluation split is fixed per input CSV across fractions AND training seeds.
Training permutations are nested within each seed. Unselected training-pool rows
are excluded from both fitting and evaluation. Artifacts go to a separate root.
Existing outputs resume automatically when the experiment configuration matches.
"""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent


def atomic_csv(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def prepare_output(args):
    """Accept old config.json files; worker count may change on restart."""
    config = json.loads(json.dumps(vars(args), default=str))
    config_path = args.output_dir / "config.json"
    if args.output_dir.exists():
        if not config_path.is_file():
            raise ValueError(f"Cannot resume without configuration: {config_path}")
        previous = json.loads(config_path.read_text())
        differences = [key for key in set(previous) | set(config)
                       if key != "n_jobs" and previous.get(key) != config.get(key)]
        if differences:
            raise ValueError("Resume configuration differs: " + ", ".join(sorted(differences))
                             + ". Use the original settings or a different --output-dir.")
        print(f"Resuming from {args.output_dir}", flush=True)
    else:
        args.output_dir.mkdir(parents=True)
        temporary = config_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(config, indent=2))
        temporary.replace(config_path)


def load_finished_record(path, expected, precision_ks, prediction_file):
    """A valid condition CSV is the checkpoint; failures/partial writes are retried."""
    if not path.is_file():
        return None
    try:
        records = pd.read_csv(path)
        if len(records) != 1:
            return None
        record = records.iloc[0].to_dict()
        for key, value in expected.items():
            if isinstance(value, (int, float)):
                if not np.isclose(float(record.get(key, np.nan)), value, rtol=1e-10):
                    return None
            elif record.get(key) != value:
                return None
        if record.get("status") == "skipped":
            return record if record.get("message") == "Only one class in training sample" else None
        if record.get("status") not in {"completed", "partial"}:
            return None
        if not prediction_file.is_file():
            return None
        required = {"accuracy_top_pi", "positive_rate_eval_score", "n_eval_score"}
        required.update(f"precision_at_{k}" for k in precision_ks)
        if not required.issubset(record):
            return None
        if record.get("n_eval_score") != expected["n_eval_fixed"]:
            return None
        if record.get("status") == "partial" and "only one class" not in str(record.get("message")):
            return None
        return record
    except (ValueError, TypeError, OSError, pd.errors.ParserError):
        return None


def make_split(n, eval_frac, eval_seed, seeds, fractions):
    """Return fixed evaluation indices and nested training indices (original row IDs)."""
    n_eval = int(round(n * eval_frac))
    if not 1 <= n_eval < n:
        raise ValueError("Evaluation split must contain at least one row and leave training rows")
    order = np.random.default_rng(eval_seed).permutation(n)
    evaluation = np.sort(order[:n_eval])
    pool = np.sort(order[n_eval:])
    training = {}
    for seed in seeds:
        permutation = np.random.default_rng(seed).permutation(pool)
        for fraction in fractions:
            count = int(round(n * fraction))
            if not 2 <= count <= len(pool):
                raise ValueError(f"sample_frac={fraction}: training count {count} outside [2, {len(pool)}]")
            training[(seed, fraction)] = np.sort(permutation[:count])
    return evaluation, training


def plot_comparison(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [c for c in ["accuracy_top_pi", "roc_auc", "auprc", "ap_lift"]
               + [c for c in summary if c.startswith("precision_at_")] if c in summary]
    if not metrics:
        print("No valid metric columns; comparison plots skipped")
        return
    # First summarize seeds within each input, then inputs within a truepairs group.
    # The SD shown is between input parameter conditions, not a confidence interval.
    by_input = summary.groupby(["input_file", "truepairs", "sample_frac"])[metrics].mean()
    stats = by_input.groupby(["truepairs", "sample_frac"]).agg(["mean", "std", "count"])
    stats.to_csv(output / "comparison_stats.csv")
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))
        for group, frame in stats.groupby(level="truepairs", sort=True):
            frame = frame.droplevel("truepairs").sort_index()
            ax.errorbar(frame.index * 100, frame[(metric, "mean")],
                        yerr=frame[(metric, "std")].fillna(0), marker="o", capsize=3,
                        label=group)
        if metric == "ap_lift":
            ax.axhline(1, color="gray", linestyle="--", label="Approx. random baseline")
        ax.set(xlabel="Labeled training rows / all input rows (%)", ylabel=metric,
               title="Fixed evaluation rows; mean ± SD across parameter conditions")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
        fig.text(.5, .015, "Training seeds are averaged within each input first. SD is not a confidence interval.",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .05, 1, 1))
        fig.savefig(output / f"{metric}_by_sample_frac.png", dpi=200)
        plt.close(fig)


def run_input(item, args):
    from evaluate_prediction_all_patterns import evaluate_one_pair
    path, ratio = item
    df = pd.read_csv(path)
    required = {"source_label", "target_label", "pi_score", "m_source", "c_source"}
    if required - set(df):
        raise ValueError(f"{path}: missing {sorted(required - set(df))}")
    if "index" in df:
        raise ValueError(f"{path}: reserved column 'index' already exists")
    if df[["source_label", "target_label"]].isna().any().any():
        raise ValueError(f"{path}: missing ground-truth labels")
    df.insert(0, "index", np.arange(len(df)))
    evaluation, training = make_split(len(df), args.eval_frac, args.eval_seed,
                                      args.seeds, args.sample_fracs)
    input_root = args.output_dir / path.parent.name / path.stem
    input_root.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame({"index": evaluation}), input_root / "evaluation_indices.csv")
    # Ground truth for scoring is kept separately from the model input.
    eval_file = input_root / "evaluation_labels.csv"
    expected_eval = df.iloc[evaluation].reset_index(drop=True)
    if eval_file.exists():
        try:
            pd.testing.assert_frame_equal(pd.read_csv(eval_file), expected_eval, check_dtype=False)
        except (AssertionError, ValueError, pd.errors.ParserError) as exc:
            raise ValueError(f"Saved evaluation data differ from current input: {eval_file}") from exc
    else:
        atomic_csv(expected_eval, eval_file)
    results = []
    resumed = 0
    for (seed, fraction), train in training.items():
        folder = input_root / f"seed{seed}" / f"frac{fraction:g}"
        folder.mkdir(parents=True, exist_ok=True)
        label_file = folder / (path.stem + "_addlabels.csv")
        prediction_file = folder / (path.stem + "_prediction.csv")
        labeled = df.iloc[train].copy()
        labeled["label"] = (labeled.source_label == labeled.target_label).astype(int)
        rate = float(labeled.label.mean())
        record = dict(input_file=str(path), truepairs=f"truepairs{ratio}", seed=seed,
                      sample_frac=fraction, n_all=len(df), n_train=len(train),
                      n_eval_fixed=len(evaluation), train_positive_rate=rate,
                      realized_sample_frac=len(train) / len(df))
        checkpoint = folder / "evaluation_summary.csv"
        cached = load_finished_record(checkpoint, record, args.precision_ks, prediction_file)
        if cached is not None:
            results.append(cached)
            resumed += 1
            continue
        unlabeled = df.iloc[evaluation].copy()
        unlabeled["label"] = np.nan
        atomic_csv(pd.concat([labeled, unlabeled], ignore_index=True), label_file)
        if labeled.label.nunique() < 2:
            record.update(status="skipped", message="Only one class in training sample")
        else:
            command = [sys.executable, str(args.logistic_script), "--input", str(label_file),
                       "--output", str(prediction_file), "--label-col", "label", "--id-col", "index",
                       "--positive-rate", str(rate), "--covariate-cols", "pi_score,m_source,c_source",
                       "--top-pi-label"]
            completed = subprocess.run(command, capture_output=True, text=True)
            (folder / "logistic.log").write_text(completed.stdout + completed.stderr)
            if completed.returncode:
                record.update(status="failed", message=f"Logistic exit={completed.returncode}; see logistic.log")
            else:
                predictions = pd.read_csv(prediction_file)
                if (predictions["index"].duplicated().any()
                        or set(predictions["index"]) != set(evaluation)
                        or predictions[["calibrated_pred_prob", "predicted_label_top_pi"]].isna().any().any()):
                    raise ValueError(f"Incomplete or duplicated fixed evaluation predictions: {prediction_file}")
                record.update(evaluate_one_pair(eval_file, prediction_file, precision_ks=args.precision_ks))
                p = record.get("positive_rate_eval_score")
                ap = record.get("auprc")
                record["ap_lift"] = ap / p if ap is not None and p is not None and 0 < p < 1 else None
        atomic_csv(pd.DataFrame([record]), checkpoint)
        results.append(record)
    print(f"Finished {path}: {len(results)} conditions ({resumed} resumed, {len(results) - resumed} processed)", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default=BASE / "output/openai")
    parser.add_argument("--output-dir", type=Path, default=BASE / "sample_frac_experiments/openai")
    parser.add_argument("--logistic-script", type=Path,
                        default=BASE.parent / "meddic/prevalence_calibrated_logistic.py")
    parser.add_argument("--sample-fracs", type=float, nargs="+", default=[.05, .1, .2, .4])
    parser.add_argument("--eval-frac", type=float, default=.2, help="Fixed evaluation fraction of ALL rows")
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--truepair-ratios", nargs="+", default=["1_0", "0_8", "0_6", "0_4", "0_2"],
                        choices=["1_0", "0_8", "0_6", "0_4", "0_2"])
    parser.add_argument("--precision-ks", type=int, nargs="+", default=[10, 50, 100])
    parser.add_argument("--n-jobs", type=int, default=1)
    args = parser.parse_args()
    if not 0 < args.eval_frac < 1 or any(not 0 < f <= 1 - args.eval_frac for f in args.sample_fracs):
        parser.error("Require 0 < eval-frac < 1 and 0 < sample-fracs <= 1 - eval-frac")
    if args.n_jobs < 1 or min(args.precision_ks) < 1 or min(args.seeds + [args.eval_seed]) < 0:
        parser.error("Require positive n-jobs/K and nonnegative seeds")
    args.sample_fracs = sorted(set(args.sample_fracs))
    args.seeds = sorted(set(args.seeds))
    args.precision_ks = sorted(set(args.precision_ks))
    args.root_dir = args.root_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    args.logistic_script = args.logistic_script.resolve()
    if not args.logistic_script.is_file():
        parser.error(f"Missing logistic script: {args.logistic_script}")
    inputs = sorted(set((path, ratio) for ratio in args.truepair_ratios
                        for path in args.root_dir.glob(f"alpha*_rho*_eps*/feat_source_truepairs{ratio}_to_feat_target_truepairs{ratio}.csv")))
    if not inputs:
        parser.error(f"No MeSH matching CSVs found: {args.root_dir}")
    # Fail before creating artifacts if runtime dependencies are unavailable.
    import evaluate_prediction_all_patterns  # noqa: F401
    prepare_output(args)
    print(f"{len(inputs)} inputs × {len(args.seeds)} seeds × {len(args.sample_fracs)} fractions", flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=args.n_jobs) as executor:
        for result in executor.map(lambda item: run_input(item, args), inputs):
            records.extend(result)
    summary = pd.DataFrame(records)
    atomic_csv(summary, args.output_dir / "evaluation_summary.csv")
    plot_comparison(summary, args.output_dir)
    print(summary.status.value_counts())
    if (summary.status == "failed").any():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
