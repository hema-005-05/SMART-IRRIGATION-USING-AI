import numpy as np
import pandas as pd


def regression_metrics(actual, pred):
    err = actual - pred
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    return (np.mean(np.abs(err)), np.sqrt(np.mean(err ** 2)),
            1 - np.sum(err ** 2) / ss_tot)


def classification_metrics(actual, pred):
    tp = np.sum(actual & pred); fp = np.sum(~actual & pred)
    fn = np.sum(actual & ~pred); tn = np.sum(~actual & ~pred)
    acc = (tp + tn) / len(actual)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return acc, prec, rec, f1


def category(m, dry, wet):
    return np.where(m < dry, 0, np.where(m > wet, 2, 1))


def evaluate(actual, estimates, dry, wet):
    """estimates: dict name -> moisture estimate array (same length as actual)."""
    rows = []
    for name, est in estimates.items():
        mae, rmse, r2 = regression_metrics(actual, est)
        cat_acc = np.mean(category(actual, dry, wet) == category(est, dry, wet))
        acc, prec, rec, f1 = classification_metrics(actual < dry, est < dry)
        rows.append({"Algorithm": name, "MAE (%)": mae, "RMSE (%)": rmse, "R2": r2,
                     "Category Acc": cat_acc, "Irrigation Acc": acc,
                     "Precision": prec, "Recall": rec, "F1": f1})
    return pd.DataFrame(rows).round(4)
