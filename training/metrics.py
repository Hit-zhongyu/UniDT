from __future__ import annotations

import math
from typing import Dict

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def concordance_index(labels: np.ndarray, predictions: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.float64).ravel()
    predictions = np.asarray(predictions, dtype=np.float64).ravel()
    ranks = (np.unique(predictions, return_inverse=True)[1].ravel() + 1).tolist()
    tree = [0] * (max(ranks, default=0) + 1)

    def count_up_to(rank: int) -> int:
        total = 0
        while rank > 0:
            total += tree[rank]
            rank -= rank & -rank
        return total

    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    starts = np.flatnonzero(
        np.r_[True, sorted_labels[1:] != sorted_labels[:-1]]
    ).tolist()
    concordant, pairs, seen = 0.0, 0, 0
    for start, end in zip(starts, starts[1:] + [len(order)]):
        group = [ranks[index] for index in order[start:end].tolist()]
        for rank in group:
            lower = count_up_to(rank - 1)
            concordant += lower + 0.5 * (count_up_to(rank) - lower)
        pairs += seen * len(group)
        for rank in group:
            while rank < len(tree):
                tree[rank] += 1
                rank += rank & -rank
        seen += len(group)
    return concordant / pairs if pairs else float("nan")


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    predictions: np.ndarray,
) -> Dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(labels, predictions)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(labels, probabilities))
        metrics["pr_auc"] = float(average_precision_score(labels, probabilities))
    except ValueError:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    return metrics


def regression_metrics(labels: np.ndarray, predictions: np.ndarray) -> Dict[str, float]:
    mse = float(mean_squared_error(labels, predictions))
    spearman_result = spearmanr(labels, predictions)
    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": float(mean_absolute_error(labels, predictions)),
        "pearson": _safe_correlation(labels, predictions),
        "spearman": float(spearman_result.statistic),
        "ci": concordance_index(labels, predictions),
    }


def uncertain_metrics(labels, prediction, uncertainty):
    errors = np.asarray(prediction) != np.asarray(labels)
    uncertainty = np.asarray(uncertainty)
    if np.unique(errors).size != 2:
        raise ValueError(
            "Error-detection AUROC requires both correct and incorrect predictions"
        )
    order = np.argsort(uncertainty, kind="stable")
    ordered = uncertainty[order]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]) + 1, len(errors)]
    risk = np.cumsum(errors[order])[ends - 1] / ends
    coverage = ends / len(errors)
    aurc = float(np.sum(risk * np.diff(np.r_[0.0, coverage])))
    return {
        "error_auroc": float(roc_auc_score(errors, uncertainty)),
        "error_average_precision": float(average_precision_score(errors, uncertainty)),
        "aurc": aurc,
        "error_rate": float(errors.mean()),
        "mean_uncertainty": float(uncertainty.mean()),
        "mean_uncertainty_correct": float(uncertainty[~errors].mean()),
        "mean_uncertainty_incorrect": float(uncertainty[errors].mean()),
    }
