"""Comprehensive pathology model evaluation: clinical metrics, calibration, CIs, and subgroup analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from src.config import PROJECT_ROOT, get_config, get_logger
from src.models.architectures import create_model
from src.training.train import CohortImageDataset

logger = get_logger("evaluation.evaluate")


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.any():
            ece += (mask.mean()) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def select_validation_threshold(val_probs: np.ndarray, val_true: np.ndarray, pos_idx: int) -> float:
    """Select optimal binary probability threshold on validation data maximizing Youden's J."""
    if val_probs.shape[1] != 2 or len(np.unique(val_true)) < 2:
        return 0.5
    pos_scores = val_probs[:, pos_idx]
    best_thresh = 0.5
    best_j = -1.0
    y_bin = (val_true == pos_idx).astype(int)
    for t in np.linspace(0.15, 0.85, 71):
        preds = (pos_scores >= t).astype(int)
        tp = int(((preds == 1) & (y_bin == 1)).sum())
        fn = int(((preds == 0) & (y_bin == 1)).sum())
        tn = int(((preds == 0) & (y_bin == 0)).sum())
        fp = int(((preds == 1) & (y_bin == 0)).sum())
        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        j = sens + spec - 1.0
        if j > best_j:
            best_j = j
            best_thresh = float(t)
    return round(best_thresh, 3)


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, metric_fn: Any, n_boot: int = 300, seed: int = 42) -> tuple[float, float]:
    if len(y_true) < 4:
        val = float(metric_fn(y_true, y_pred))
        return round(val, 4), round(val, 4)
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


def compute_metrics_bundle(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    threshold: float = 0.5,
    n_boot: int = 300,
) -> dict[str, Any]:
    num_classes = len(classes)
    if num_classes == 2:
        pos_idx = 1 if "malignant" not in classes else classes.index("malignant")
        y_pred = np.where(probs[:, pos_idx] >= threshold, pos_idx, 1 - pos_idx)
    else:
        pos_idx = 0
        y_pred = probs.argmax(axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # Sensitivity, specificity, FNR, FPR (macro or positive-class vs rest)
    sensitivities, specificities, fnrs, fprs = [], [], [], []
    for i in range(num_classes):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        sensitivities.append(sens)
        specificities.append(spec)
        fnrs.append(1.0 - sens)
        fprs.append(1.0 - spec)

    if num_classes == 2:
        sensitivity = sensitivities[pos_idx]
        specificity = specificities[pos_idx]
        fnr = fnrs[pos_idx]
        fpr = fprs[pos_idx]
    else:
        sensitivity = float(np.mean(sensitivities))
        specificity = float(np.mean(specificities))
        fnr = float(np.mean(fnrs))
        fpr = float(np.mean(fprs))

    roc_auc = None
    pr_auc = None
    brier = None
    try:
        if num_classes == 2 and len(np.unique(y_true)) == 2:
            y_bin = (y_true == pos_idx).astype(int)
            roc_auc = float(roc_auc_score(y_bin, probs[:, pos_idx]))
            pr_auc = float(average_precision_score(y_bin, probs[:, pos_idx]))
            brier = float(brier_score_loss(y_bin, probs[:, pos_idx]))
        elif len(np.unique(y_true)) > 1:
            y_oh = label_binarize(y_true, classes=list(range(num_classes)))
            roc_auc = float(roc_auc_score(y_oh, probs, average="macro", multi_class="ovr"))
            pr_auc = float(average_precision_score(y_oh, probs, average="macro"))
            brier = float(np.mean((y_oh - probs) ** 2))
    except Exception:
        pass

    ece = compute_ece(probs, y_true, n_bins=int(get_config().get("evaluation", {}).get("ece_bins", 10)))
    acc_ci = bootstrap_ci(y_true, y_pred, accuracy_score, n_boot=n_boot)
    f1_ci = bootstrap_ci(y_true, y_pred, lambda a, b: f1_score(a, b, average="macro", zero_division=0), n_boot=n_boot)

    return {
        "sample_count": int(len(y_true)),
        "threshold_used": threshold,
        "accuracy": round(acc, 4),
        "accuracy_95ci": list(acc_ci),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_95ci": list(f1_ci),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision_macro": round(precision, 4),
        "recall_macro": round(recall, 4),
        "false_negative_rate": round(fnr, 4),
        "false_positive_rate": round(fpr, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "brier_score": round(brier, 4) if brier is not None else None,
        "ece": round(ece, 4),
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }


def evaluate_checkpoint(ckpt_path: Path, cohort_csv: Path) -> dict[str, Any]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = payload["architecture"]
    classes: list[str] = payload["classes"]
    class_to_idx: dict[str, int] = payload["class_to_idx"]
    modality = payload["modality"]
    temperature = float(payload.get("temperature", 1.0))

    model = create_model(arch, num_classes=len(classes), pretrained=False)
    model.load_state_dict(payload["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    df = pd.read_csv(cohort_csv)

    def _predict_df(sub_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ds = CohortImageDataset(sub_df, class_to_idx, modality=modality, is_train=False)
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
        all_probs, all_y = [], []
        with torch.no_grad():
            for x, y in loader:
                logits = model(x.to(device)) / max(0.1, temperature)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)
                all_y.append(y.numpy())
        return np.concatenate(all_y, axis=0), np.concatenate(all_probs, axis=0)

    # Select threshold ONLY on validation split
    val_df = df[df["split"] == "val"]
    threshold = 0.5
    if not val_df.empty and len(classes) == 2:
        pos_idx = 1 if "malignant" not in classes else classes.index("malignant")
        val_y, val_probs = _predict_df(val_df)
        threshold = select_validation_threshold(val_probs, val_y, pos_idx)

    split_results: dict[str, Any] = {}
    for split_name in ("val", "internal_test", "external_test"):
        sub = df[df["split"] == split_name]
        if sub.empty:
            continue
        y_true, probs = _predict_df(sub)
        metrics = compute_metrics_bundle(y_true, probs, classes, threshold=threshold)
        # Subgroup analysis by dataset_id and staining when available
        subgroups = {}
        for col in ("dataset_id", "staining", "magnification"):
            if col in sub.columns and sub[col].nunique() > 1:
                col_metrics = {}
                for val_name, grp in sub.groupby(col):
                    if len(grp) >= 4:
                        gy, gp = _predict_df(grp)
                        col_metrics[str(val_name)] = compute_metrics_bundle(gy, gp, classes, threshold=threshold, n_boot=100)
                if col_metrics:
                    subgroups[col] = col_metrics
        metrics["subgroups"] = subgroups
        split_results[split_name] = metrics

    return {
        "cohort": payload["cohort"],
        "organ": payload["organ"],
        "modality": modality,
        "architecture": arch,
        "temperature": temperature,
        "checkpoint_path": str(ckpt_path),
        "splits": split_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained pathology checkpoints")
    parser.add_argument("--cohort", type=str, default=None)
    args = parser.parse_args()

    ckpt_root = PROJECT_ROOT / "checkpoints"
    splits_dir = PROJECT_ROOT / "data" / "splits"
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_evals = []
    comparison_rows = []
    for cohort_dir in sorted(ckpt_root.iterdir()):
        if not cohort_dir.is_dir():
            continue
        if args.cohort and cohort_dir.name != args.cohort:
            continue
        cohort_csv = splits_dir / f"{cohort_dir.name}_splits.csv"
        if not cohort_csv.exists():
            continue
        for ckpt in sorted(cohort_dir.glob("*_best.pt")):
            res = evaluate_checkpoint(ckpt, cohort_csv)
            all_evals.append(res)
            for split_name, m in res["splits"].items():
                comparison_rows.append(
                    {
                        "cohort": res["cohort"],
                        "architecture": res["architecture"],
                        "split": split_name,
                        "sample_count": m["sample_count"],
                        "accuracy": m["accuracy"],
                        "balanced_accuracy": m["balanced_accuracy"],
                        "macro_f1": m["macro_f1"],
                        "sensitivity": m["sensitivity"],
                        "specificity": m["specificity"],
                        "roc_auc": m["roc_auc"],
                        "pr_auc": m["pr_auc"],
                        "ece": m["ece"],
                        "brier_score": m["brier_score"],
                    }
                )

    with open(reports_dir / "evaluation_results.json", "w", encoding="utf-8") as fh:
        json.dump(all_evals, fh, indent=2)
    pd.DataFrame(comparison_rows).to_csv(reports_dir / "model_comparison.csv", index=False)
    print(json.dumps({"evaluated_checkpoints": len(all_evals), "rows": comparison_rows}, indent=2))


if __name__ == "__main__":
    main()
