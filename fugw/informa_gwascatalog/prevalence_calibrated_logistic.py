#!/usr/bin/env python3
# prevalence_calibrated_logistic_with_matrix_scores_and_covariates.py

import argparse
import numpy as np
import pandas as pd

from scipy.special import expit, logit
from scipy.optimize import brentq

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA, TruncatedSVD, KernelPCA
from sklearn.manifold import MDS


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Regularized logistic regression with prevalence calibration, "
            "matrix-derived scores, and optional covariates."
        )
    )

    parser.add_argument("--input", required=True, help="Main input CSV.")
    parser.add_argument("--output", default="predictions.csv", help="Output CSV.")

    parser.add_argument(
        "--label-col",
        default="label",
        help="Label column. Positive=1, negative=0, unlabeled=NA.",
    )

    parser.add_argument(
        "--id-col",
        required=True,
        help="ID column used to align the main table and matrix.",
    )

    parser.add_argument(
        "--positive-rate",
        type=float,
        default=None,
        help="Assumed positive rate in unlabeled data. If omitted, use labeled prevalence.",
    )

    parser.add_argument(
        "--C",
        type=float,
        default=None,
        help="Inverse regularization strength. If omitted, selected by CV.",
    )

    parser.add_argument(
        "--penalty",
        choices=["l2", "l1", "elasticnet"],
        default="l2",
        help="Regularization type.",
    )

    parser.add_argument(
        "--l1-ratio",
        type=float,
        default=0.5,
        help="Elastic net mixing parameter.",
    )

    parser.add_argument(
        "--top-pi-label",
        action="store_true",
        help="Assign hard labels by selecting top positive-rate fraction as positive.",
    )

    # Covariates
    parser.add_argument(
        "--covariate-cols",
        default=None,
        help=(
            "Comma-separated covariate columns in the main input CSV. "
            "Example: --covariate-cols age,score,residual"
        ),
    )

    parser.add_argument(
        "--covariate-file",
        default=None,
        help=(
            "Optional text file containing one covariate column name per line. "
            "Used together with or instead of --covariate-cols."
        ),
    )

    parser.add_argument(
        "--use-all-numeric-covariates",
        action="store_true",
        help=(
            "Use all numeric columns in the main CSV as covariates, "
            "excluding ID, label, and matrix score columns."
        ),
    )

    parser.add_argument(
        "--use-only-covariates",
        action="store_true",
        help="Use only specified covariates, ignoring matrix-derived scores.",
    )

    parser.add_argument(
        "--use-only-matrix-scores",
        action="store_true",
        help="Use only matrix-derived scores, ignoring covariates.",
    )

    # Matrix-related arguments
    parser.add_argument(
        "--matrix-file",
        default=None,
        help=(
            "Optional CSV file containing a feature, similarity, or distance matrix. "
            "Rows must be aligned by --matrix-id-col."
        ),
    )

    parser.add_argument(
        "--matrix-id-col",
        default=None,
        help=(
            "ID column in the matrix file. If omitted, use --id-col. "
            "For square similarity/distance matrices, this should be the row ID column."
        ),
    )

    parser.add_argument(
        "--matrix-type",
        choices=["feature", "similarity", "distance"],
        default="feature",
        help="Type of matrix supplied by --matrix-file.",
    )

    parser.add_argument(
        "--matrix-reducer",
        choices=["pca", "svd", "kernel_pca", "mds"],
        default=None,
        help=(
            "Dimensionality reduction method. "
            "If omitted, defaults are: feature->pca, similarity->kernel_pca, distance->mds."
        ),
    )

    parser.add_argument(
        "--n-components",
        type=int,
        default=10,
        help="Number of matrix-derived score components.",
    )

    parser.add_argument(
        "--save-score-file",
        default=None,
        help="Optional output CSV for matrix-derived scores.",
    )

    parser.add_argument(
        "--save-feature-file",
        default=None,
        help="Optional output CSV for final model features.",
    )

    return parser.parse_args()


def check_positive_rate(pi):
    if pi <= 0 or pi >= 1:
        raise ValueError("positive_rate must be between 0 and 1.")


def calibrate_intercept_shift(raw_prob, target_prevalence):
    """
    Find shift c such that:
        mean(sigmoid(logit(raw_prob) + c)) = target_prevalence
    """

    eps = 1e-12
    raw_prob = np.clip(raw_prob, eps, 1 - eps)
    raw_logit = logit(raw_prob)

    def objective(c):
        return expit(raw_logit + c).mean() - target_prevalence

    lower, upper = -100.0, 100.0

    if objective(lower) > 0 or objective(upper) < 0:
        raise RuntimeError(
            "Could not bracket calibration root. "
            "Check positive rate or predicted probabilities."
        )

    c_hat = brentq(objective, lower, upper)
    calibrated_prob = expit(raw_logit + c_hat)

    return calibrated_prob, c_hat


def build_model(args, n_labeled, minority_count=None):
    if args.C is not None:
        if args.penalty == "elasticnet":
            clf = LogisticRegression(
                C=args.C,
                penalty="elasticnet",
                solver="saga",
                l1_ratio=args.l1_ratio,
                max_iter=10000,
                class_weight="balanced",
            )
        elif args.penalty == "l1":
            clf = LogisticRegression(
                C=args.C,
                penalty="l1",
                solver="saga",
                max_iter=10000,
                class_weight="balanced",
            )
        else:
            clf = LogisticRegression(
                C=args.C,
                penalty="l2",
                solver="lbfgs",
                max_iter=10000,
                class_weight="balanced",
            )
    else:
        cv = min(5, minority_count if minority_count is not None else n_labeled)

        if cv < 2:
            raise ValueError("At least 2 labeled samples are required.")

        if args.penalty == "elasticnet":
            clf = LogisticRegressionCV(
                Cs=10,
                cv=cv,
                penalty="elasticnet",
                solver="saga",
                l1_ratios=[args.l1_ratio],
                max_iter=10000,
                class_weight="balanced",
                scoring="neg_log_loss",
            )
        elif args.penalty == "l1":
            clf = LogisticRegressionCV(
                Cs=10,
                cv=cv,
                penalty="l1",
                solver="saga",
                max_iter=10000,
                class_weight="balanced",
                scoring="neg_log_loss",
            )
        else:
            clf = LogisticRegressionCV(
                Cs=10,
                cv=cv,
                penalty="l2",
                solver="lbfgs",
                max_iter=10000,
                class_weight="balanced",
                scoring="neg_log_loss",
            )

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ]
    )


def default_reducer(matrix_type):
    if matrix_type == "feature":
        return "pca"
    if matrix_type == "similarity":
        return "kernel_pca"
    if matrix_type == "distance":
        return "mds"
    raise ValueError(f"Unknown matrix_type: {matrix_type}")


def load_and_align_matrix(args, main_df):
    matrix_id_col = args.matrix_id_col or args.id_col

    mat_df = pd.read_csv(args.matrix_file)

    if matrix_id_col not in mat_df.columns:
        raise ValueError(f"Matrix ID column '{matrix_id_col}' not found in matrix file.")

    main_ids = main_df[args.id_col].astype(str).values
    mat_df[matrix_id_col] = mat_df[matrix_id_col].astype(str)

    mat_df = mat_df.set_index(matrix_id_col)

    missing = set(main_ids) - set(mat_df.index)
    if missing:
        example = list(missing)[:5]
        raise ValueError(
            f"Some IDs in main input are missing from matrix file. Examples: {example}"
        )

    mat_df = mat_df.loc[main_ids]

    return mat_df


def compute_feature_matrix_scores(mat_df, reducer_name, n_components):
    X_mat = mat_df.apply(pd.to_numeric, errors="coerce").values

    X_mat = SimpleImputer(strategy="median").fit_transform(X_mat)
    X_mat = StandardScaler().fit_transform(X_mat)

    max_components = min(X_mat.shape[0], X_mat.shape[1])
    n_components = min(n_components, max_components)

    if reducer_name == "pca":
        reducer = PCA(n_components=n_components, random_state=0)
    elif reducer_name == "svd":
        reducer = TruncatedSVD(n_components=n_components, random_state=0)
    else:
        raise ValueError("For matrix_type='feature', reducer must be 'pca' or 'svd'.")

    scores = reducer.fit_transform(X_mat)

    explained = None
    if hasattr(reducer, "explained_variance_ratio_"):
        explained = reducer.explained_variance_ratio_

    return scores, explained


def compute_similarity_matrix_scores(mat_df, reducer_name, n_components):
    if reducer_name != "kernel_pca":
        raise ValueError("For matrix_type='similarity', reducer should be 'kernel_pca'.")

    K = mat_df.apply(pd.to_numeric, errors="coerce").values
    K = SimpleImputer(strategy="median").fit_transform(K)

    if K.shape[0] != K.shape[1]:
        raise ValueError("Similarity matrix must be square.")

    K = 0.5 * (K + K.T)

    n_components = min(n_components, K.shape[0])

    reducer = KernelPCA(
        n_components=n_components,
        kernel="precomputed",
        eigen_solver="auto",
        random_state=0,
    )

    scores = reducer.fit_transform(K)

    return scores, None


def compute_distance_matrix_scores(mat_df, reducer_name, n_components):
    if reducer_name != "mds":
        raise ValueError("For matrix_type='distance', reducer should be 'mds'.")

    D = mat_df.apply(pd.to_numeric, errors="coerce").values
    D = SimpleImputer(strategy="median").fit_transform(D)

    if D.shape[0] != D.shape[1]:
        raise ValueError("Distance matrix must be square.")

    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)

    n_components = min(n_components, D.shape[0] - 1)

    reducer = MDS(
        n_components=n_components,
        dissimilarity="precomputed",
        random_state=0,
        normalized_stress="auto",
    )

    scores = reducer.fit_transform(D)

    return scores, None


def compute_matrix_scores(args, main_df):
    if args.matrix_file is None:
        return None, []

    reducer_name = args.matrix_reducer or default_reducer(args.matrix_type)

    mat_df = load_and_align_matrix(args, main_df)

    if args.matrix_type == "feature":
        scores, explained = compute_feature_matrix_scores(
            mat_df=mat_df,
            reducer_name=reducer_name,
            n_components=args.n_components,
        )
    elif args.matrix_type == "similarity":
        scores, explained = compute_similarity_matrix_scores(
            mat_df=mat_df,
            reducer_name=reducer_name,
            n_components=args.n_components,
        )
    elif args.matrix_type == "distance":
        scores, explained = compute_distance_matrix_scores(
            mat_df=mat_df,
            reducer_name=reducer_name,
            n_components=args.n_components,
        )
    else:
        raise ValueError(f"Unknown matrix_type: {args.matrix_type}")

    score_cols = [
        f"{args.matrix_type}_{reducer_name}_score_{i + 1}"
        for i in range(scores.shape[1])
    ]

    score_df = pd.DataFrame(scores, columns=score_cols)
    score_df.insert(0, args.id_col, main_df[args.id_col].values)

    if explained is not None:
        for i, ratio in enumerate(explained):
            print(
                f"{args.matrix_type}_{reducer_name}_score_{i + 1} "
                f"explained_variance_ratio={ratio:.6f}"
            )

    if args.save_score_file is not None:
        score_df.to_csv(args.save_score_file, index=False)

    return score_df, score_cols


def read_covariates_from_file(path):
    cols = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            col = line.strip()
            if col and not col.startswith("#"):
                cols.append(col)
    return cols


def get_covariate_columns(args, df, matrix_score_cols):
    covariate_cols = []

    if args.covariate_cols:
        covariate_cols.extend(
            [c.strip() for c in args.covariate_cols.split(",") if c.strip()]
        )

    if args.covariate_file:
        covariate_cols.extend(read_covariates_from_file(args.covariate_file))

    if args.use_all_numeric_covariates:
        excluded = set([args.id_col, args.label_col]) | set(matrix_score_cols)

        all_numeric = [
            c for c in df.columns
            if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
        ]

        covariate_cols.extend(all_numeric)

    # Remove duplicates while preserving order.
    seen = set()
    covariate_cols = [
        c for c in covariate_cols
        if not (c in seen or seen.add(c))
    ]

    missing = [c for c in covariate_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Covariate columns not found in input CSV: {missing}")

    non_numeric = [
        c for c in covariate_cols
        if not pd.api.types.is_numeric_dtype(df[c])
    ]
    if non_numeric:
        raise ValueError(
            "All covariates must be numeric. "
            f"Non-numeric covariates found: {non_numeric}"
        )

    return covariate_cols


def select_feature_columns(args, covariate_cols, matrix_score_cols):
    if args.use_only_covariates and args.use_only_matrix_scores:
        raise ValueError(
            "Do not specify both --use-only-covariates and --use-only-matrix-scores."
        )

    if args.use_only_covariates:
        feature_cols = covariate_cols
    elif args.use_only_matrix_scores:
        feature_cols = matrix_score_cols
    else:
        feature_cols = covariate_cols + matrix_score_cols

    if len(feature_cols) == 0:
        raise ValueError(
            "No features selected. Specify covariates, matrix file, or both."
        )

    return feature_cols


def main():
    args = parse_args()

    df = pd.read_csv(args.input)

    if args.label_col not in df.columns:
        raise ValueError(f"Label column '{args.label_col}' not found.")

    if args.id_col not in df.columns:
        raise ValueError(f"ID column '{args.id_col}' not found.")

    label = df[args.label_col]

    labeled_mask = label.notna()
    unlabeled_mask = label.isna()

    if labeled_mask.sum() == 0:
        raise ValueError("No labeled samples found.")

    if unlabeled_mask.sum() == 0:
        raise ValueError("No unlabeled samples found.")

    y_labeled = label.loc[labeled_mask].astype(int)

    if not set(y_labeled.unique()).issubset({0, 1}):
        raise ValueError("Labels must be 0, 1, or NA.")

    if y_labeled.nunique() < 2:
        raise ValueError("Both positive and negative labeled samples are required.")

    if args.positive_rate is None:
        positive_rate = float(y_labeled.mean())
    else:
        positive_rate = float(args.positive_rate)

    check_positive_rate(positive_rate)

    score_df, matrix_score_cols = compute_matrix_scores(args, df)

    if score_df is not None:
        df = df.merge(score_df, on=args.id_col, how="left")

    covariate_cols = get_covariate_columns(args, df, matrix_score_cols)

    feature_cols = select_feature_columns(
        args=args,
        covariate_cols=covariate_cols,
        matrix_score_cols=matrix_score_cols,
    )

    X = df[feature_cols]
    X_labeled = X.loc[labeled_mask]
    X_unlabeled = X.loc[unlabeled_mask]

    if y_labeled.value_counts().min() < 2 and args.C is None:
        raise ValueError("At least two labels per class needed for CV; increase sample fraction")
    model = build_model(args, n_labeled=labeled_mask.sum(), minority_count=int(y_labeled.value_counts().min()))
    model.fit(X_labeled, y_labeled)

    raw_prob_unlabeled = model.predict_proba(X_unlabeled)[:, 1]

    calibrated_prob_unlabeled, intercept_shift = calibrate_intercept_shift(
        raw_prob=raw_prob_unlabeled,
        target_prevalence=positive_rate,
    )

    result = df.loc[unlabeled_mask].copy()

    result["raw_pred_prob"] = raw_prob_unlabeled
    result["calibrated_pred_prob"] = calibrated_prob_unlabeled
    result["assumed_positive_rate"] = positive_rate
    result["calibration_intercept_shift"] = intercept_shift

    if args.top_pi_label:
        n_unlabeled = len(result)
        n_positive = int(round(positive_rate * n_unlabeled))

        order = np.argsort(-calibrated_prob_unlabeled)
        hard_label = np.zeros(n_unlabeled, dtype=int)
        hard_label[order[:n_positive]] = 1

        result["predicted_label_top_pi"] = hard_label
    else:
        result["predicted_label_0_5"] = (
            result["calibrated_pred_prob"] >= 0.5
        ).astype(int)

    output_cols = [
        args.id_col,
        "raw_pred_prob",
        "calibrated_pred_prob",
        "assumed_positive_rate",
        "calibration_intercept_shift",
    ]

    if args.top_pi_label:
        output_cols.append("predicted_label_top_pi")
    else:
        output_cols.append("predicted_label_0_5")

    output_cols.extend(feature_cols)

    result[output_cols].to_csv(args.output, index=False)

    if args.save_feature_file is not None:
        feature_out = df[[args.id_col, args.label_col] + feature_cols].copy()
        feature_out.to_csv(args.save_feature_file, index=False)

    print("Finished.")
    print(f"Input file: {args.input}")
    print(f"Output file: {args.output}")
    print(f"Number of labeled samples: {labeled_mask.sum()}")
    print(f"Number of unlabeled samples: {unlabeled_mask.sum()}")
    print(f"Number of covariates used: {len(covariate_cols)}")
    print(f"Number of matrix score columns used: {len(matrix_score_cols)}")
    print(f"Number of total features used: {len(feature_cols)}")
    print(f"Assumed positive rate: {positive_rate:.6f}")
    print(f"Mean raw probability in unlabeled data: {raw_prob_unlabeled.mean():.6f}")
    print(
        "Mean calibrated probability in unlabeled data: "
        f"{calibrated_prob_unlabeled.mean():.6f}"
    )
    print(f"Calibration intercept shift: {intercept_shift:.6f}")

    print("Covariates used:")
    if covariate_cols:
        print(", ".join(covariate_cols))
    else:
        print("(none)")

    print("Matrix score columns used:")
    if matrix_score_cols:
        print(", ".join(matrix_score_cols))
    else:
        print("(none)")


if __name__ == "__main__":
    main()