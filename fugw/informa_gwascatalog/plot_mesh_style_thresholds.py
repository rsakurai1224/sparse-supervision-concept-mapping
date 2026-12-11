"""Plot threshold composition from the saved pi+C+M logistic evaluation fits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from strict_mapping_analysis.plot_strict_mapping_evaluation import COLORS, plt, save


ROOT = Path(__file__).resolve().parent / "mesh_style_analysis"
RELATIONS = ["yes", "related", "no"]
VARIANTS = ["raw", "calibrated"]
THRESHOLDS = np.r_[np.arange(0, 1, 0.01), 1.0]
# Directory names used by the archived fits (CODER was stored as umlsbert).
SUBMISSION_EMBEDDINGS = (
    "umlsbert", "bgem3dense", "clinicalbert", "modernbertST1",
    "clinicalmodernbert", "BCmodernbertST", "openai",
)


def count_predictions(path, labels):
    predictions = pd.read_csv(path, index_col="row_id")
    if not predictions.index.is_unique or len(predictions) != len(labels):
        raise ValueError(f"Unexpected evaluation row IDs in {path}")
    relations = labels.reindex(predictions.index)
    if relations.isna().any() or not predictions.reference_label.eq(relations.eq("yes")).all():
        raise ValueError(f"Evaluation labels disagree with {path}")

    counts = np.zeros((len(VARIANTS), len(THRESHOLDS), len(RELATIONS)), dtype=np.int64)
    for i, variant in enumerate(VARIANTS):
        scores = predictions[f"{variant}_probability"]
        if not scores.between(0, 1).all():
            raise ValueError(f"Invalid {variant} probabilities in {path}")
        for j, relation in enumerate(RELATIONS):
            ordered = np.sort(scores[relations == relation].to_numpy())
            # The left insertion point counts scores strictly below each threshold.
            counts[i, :, j] = len(ordered) - np.searchsorted(ordered, THRESHOLDS, side="left")
    return counts


def write_plot(counts, folder, title, n_fits):
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    tables = []
    for variant, class_counts, ax in zip(VARIANTS, counts, axes):
        table = pd.DataFrame(class_counts, columns=[f"{r}_count" for r in RELATIONS])
        accepted = class_counts.sum(axis=1)
        n_test = accepted[0]
        if n_test == 0:
            raise ValueError(f"No held-out predictions for {title}")
        denominator = pd.Series(accepted).replace(0, np.nan)
        table["variant"] = variant
        table["threshold"] = THRESHOLDS
        table["n_fits"] = n_fits
        table["n_test"] = n_test
        table["accepted"] = accepted
        table["acceptance_rate"] = accepted / n_test
        for relation in RELATIONS:
            table[f"{relation}_fraction"] = table[f"{relation}_count"] / denominator
        table["strict_precision"] = table.yes_fraction
        total_yes = table.yes_count.iloc[0]
        table["strict_recall"] = table.yes_count / total_yes if total_yes else np.nan
        table["false_match_rate"] = (table.related_count + table.no_count) / denominator
        tables.append(table)

        valid = table.loc[accepted > 0]
        ax.stackplot(valid.threshold, *[valid[f"{r}_fraction"] for r in RELATIONS],
                     labels=RELATIONS, colors=[COLORS[r] for r in RELATIONS])
        ax.set(xlabel="Acceptance threshold", title=variant, xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("Composition among accepted candidates")
    fig.suptitle(title)
    save(fig, folder / "accepted_composition")
    table = pd.concat(tables, ignore_index=True)
    first = ["variant", "threshold", "n_fits", "n_test", "accepted", "acceptance_rate"]
    table[first + [col for col in table if col not in first]].to_csv(
        folder / "accepted_composition.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT, help="Archived mesh_style_analysis directory")
    parser.add_argument("--output-dir", type=Path, help="Directory for aggregate counts and plots")
    parser.add_argument("--submission", action="store_true",
                        help="Pool the seven submission embeddings at 5%% training on the original 40 settings")
    args = parser.parse_args()
    root = args.input_dir
    config = json.loads((root / "config.json").read_text())
    coverage = json.loads((root / "coverage.json").read_text())
    settings = coverage["common_parameter_settings"]
    embeddings, fractions = config["embedding_models"], config["sample_fracs"]
    if args.submission:
        if (len(set(settings)) != 40 or len(settings) != 40 or
                set(config["seeds"]) != set(range(42, 47)) or len(config["seeds"]) != 5):
            raise ValueError("The submission requires the archived 40 settings and seeds 42–46.")
        embeddings, fractions = SUBMISSION_EMBEDDINGS, [0.05]
    output = args.output_dir or root / "report" / (
        "submission_thresholds" if args.submission else "threshold_composition_common40")
    fit_keys = ["embedding", "pattern", "seed", "sample_frac"]
    columns = fit_keys + ["learner", "feature_set", "stage", "status"]
    summary = pd.read_csv(root / "sample_frac_experiments/evaluation_summary.csv", usecols=columns)
    selected = summary.loc[(summary.learner == "logistic") & (summary.feature_set == "pi+C+M") &
                           (summary.stage != "raw") & summary.pattern.isin(settings) &
                           summary.embedding.isin(embeddings) & summary.sample_frac.isin(fractions)]
    status = selected.set_index(fit_keys, verify_integrity=True).status
    expected = pd.MultiIndex.from_product([embeddings, settings, config["seeds"], fractions],
                                          names=fit_keys)
    if not status.index.sort_values().equals(expected.sort_values()):
        raise ValueError("The fit summary does not cover the configured common settings.")
    if not status.isin(["completed", "skipped"]).all():
        raise ValueError("Unexpected fit status in the selected logistic runs.")

    counts = {(e, f): np.zeros((len(VARIANTS), len(THRESHOLDS), len(RELATIONS)), dtype=np.int64)
              for e in embeddings for f in fractions}
    completed = status[status == "completed"].reset_index()
    for (embedding, setting), group in completed.groupby(["embedding", "pattern"]):
        run = root / "runs" / embedding / setting
        labels = pd.read_csv(run / "evaluation_labels.csv", usecols=["row_id", "relation"],
                             index_col="row_id").relation.str.strip().str.lower()
        if not labels.index.is_unique or not labels.isin(RELATIONS).all():
            raise ValueError(f"Unexpected row IDs or relations in {run}")
        for fit in group.itertuples(index=False):
            fraction = fit.sample_frac
            folder = run / f"seed{fit.seed}" / f"frac{fraction:g}" / "pi+C+M" / "logistic"
            counts[embedding, fraction] += count_predictions(folder / "predictions.csv", labels)

    fit_counts = completed.groupby(["embedding", "sample_frac"]).size()
    for fraction in fractions:
        subdir = f"sample_frac_{fraction:g}"
        detail = (f"π+C+M logistic  |  {fraction:.0%} training  |  "
                  f"{len(settings)} shared FUGW settings  |  pooled held-out predictions")
        if not args.submission:
            for embedding in embeddings:
                write_plot(counts[embedding, fraction], output / "by_embedding" / embedding / subdir,
                           f"{embedding}\n{detail}", fit_counts[embedding, fraction])
        pooled = sum(counts[embedding, fraction] for embedding in embeddings)
        total_fits = sum(fit_counts[embedding, fraction] for embedding in embeddings)
        write_plot(pooled, output if args.submission else output / "pooled" / subdir,
                   f"Informa–GWAS Catalog, all {len(embeddings)} embeddings\n{detail}", total_fits)
        print(f"{fraction:.0%} training: {total_fits} completed fits", flush=True)


if __name__ == "__main__":
    main()
