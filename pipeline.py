"""Candidate disease gene discovery from RNA-seq raw counts.

Inputs:
  counts CSV : first column = gene, other columns = samples (raw counts)
  labels CSV : columns sample,label (1 = disease, 0 = control)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_data(counts_path, labels_path):
    counts = pd.read_csv(counts_path, index_col=0).T  # samples x genes
    labels = pd.read_csv(labels_path, index_col="sample")["label"]
    counts.index = counts.index.astype(str)
    labels.index = labels.index.astype(str)
    if counts.index.has_duplicates or labels.index.has_duplicates:
        raise ValueError("Sample names must be unique")
    if set(counts.index) != set(labels.index):
        raise ValueError("Sample names in counts and labels do not match")
    if set(labels) != {0, 1}:
        raise ValueError("Labels must contain both 0 and 1, and nothing else")
    if counts.isna().any().any() or (counts < 0).any().any():
        raise ValueError("Counts must be non-negative with no missing values")
    return counts, labels.loc[counts.index].astype(int)


def log_cpm(counts):
    """Per-sample normalisation, so nothing is learned across samples."""
    cpm = counts.div(counts.sum(axis=1), axis=0) * 1e6
    return np.log2(cpm + 1)


def differential_expression(x, y):
    """Welch t-test on log-CPM with Benjamini-Hochberg correction."""
    case, control = x[y == 1], x[y == 0]
    p = stats.ttest_ind(case, control, equal_var=False).pvalue
    p = np.nan_to_num(p, nan=1.0)
    return pd.DataFrame(
        {
            "log2_diff": case.mean() - control.mean(),
            "p_value": p,
            "adj_p_value": stats.false_discovery_control(p),
        },
        index=x.columns,
    )


def cross_validate(x, y, top_k, folds, seed):
    """Gene filtering and selection happen inside each training fold."""
    models = {
        "logistic_regression": LogisticRegression(max_iter=5000, C=0.1),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed),
    }
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = {name: [] for name in models}
    selected = pd.Series(0.0, index=x.columns)

    for train, test in cv.split(x, y):
        x_train = x.iloc[train]
        genes = x.columns[(x_train > 1).mean() >= 0.2]
        k = min(top_k, len(genes))
        for name, model in models.items():
            pipe = make_pipeline(SelectKBest(f_classif, k=k), StandardScaler(), model)
            pipe.fit(x_train[genes], y.iloc[train])
            prob = pipe.predict_proba(x.iloc[test][genes])[:, 1]
            scores[name].append(roc_auc_score(y.iloc[test], prob))
        mask = pipe.named_steps["selectkbest"].get_support()
        selected[genes[mask]] += 1

    return scores, selected / folds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--counts", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    counts, y = load_data(args.counts, args.labels)
    if y.value_counts().min() < args.folds:
        raise ValueError("Each class needs at least as many samples as folds")
    x = log_cpm(counts)

    scores, stability = cross_validate(x, y, args.top_k, args.folds, args.seed)

    expressed = x.columns[(x > 1).mean() >= 0.2]
    table = differential_expression(x[expressed], y)
    table["selection_frequency"] = stability[expressed]
    table = table.sort_values(
        ["selection_frequency", "adj_p_value"], ascending=[False, True]
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "candidate_genes.csv", index_label="gene")
    summary = pd.DataFrame(
        {n: {"mean_auc": np.mean(s), "std_auc": np.std(s)} for n, s in scores.items()}
    ).T
    summary.to_csv(out / "model_scores.csv", index_label="model")
    print(summary.round(3))
    print(table.head(10))


if __name__ == "__main__":
    main()
