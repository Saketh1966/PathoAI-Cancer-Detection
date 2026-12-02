"""Training pipeline with hardware auto-config, focal/weighted loss, AMP, early stopping, and OOD stats."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

from src.config import PROJECT_ROOT, detect_hardware, get_config, get_logger
from src.models.architectures import create_model
from src.preprocessing.transforms import ReinhardNormalizer, build_modality_transforms, letterbox_rgb
from src.training.losses import build_loss, compute_class_weights

logger = get_logger("training.train")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CohortImageDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        class_to_idx: dict[str, int],
        modality: str,
        is_train: bool = False,
        image_size: int = 224,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.modality = modality
        self.image_size = image_size
        self.is_train = is_train

        cfg = get_config().get("preprocessing", {})
        mean = cfg.get("imagenet_mean", [0.485, 0.456, 0.406])
        std = cfg.get("imagenet_std", [0.229, 0.224, 0.225])
        pad_rgb = tuple(cfg.get("pad_fill_rgb", [245, 245, 245]))
        stain_method = cfg.get("stain_normalization", {}).get(modality, "none")

        from torchvision import transforms

        aug = cfg.get("augmentation", {})
        ops: list[Any] = []
        if is_train:
            ops.extend(
                [
                    transforms.RandomHorizontalFlip(p=float(aug.get("horizontal_flip_p", 0.5))),
                    transforms.RandomVerticalFlip(p=float(aug.get("vertical_flip_p", 0.5))),
                    transforms.RandomRotation(degrees=float(aug.get("rotation_degrees", 15)), fill=pad_rgb),
                    transforms.ColorJitter(
                        brightness=float(aug.get("brightness_jitter", 0.10)),
                        contrast=float(aug.get("contrast_jitter", 0.10)),
                    ),
                ]
            )
        ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
        self.tensor_transform = transforms.Compose(ops)

        # Pre-decode, stain-normalize (if histopathology), and letterbox once for fast multi-epoch CPU/GPU training
        self._cached_pils: list[Image.Image] | None = None
        if len(self.df) <= 1500:
            reinhard = ReinhardNormalizer() if (modality == "histopathology" and stain_method == "reinhard") else None
            cached: list[Image.Image] = []
            for p in self.df["image_path"]:
                with Image.open(p) as img:
                    rgb = img.convert("RGB")
                pil_224 = letterbox_rgb(rgb, size=image_size, fill_rgb=pad_rgb)
                if reinhard is not None:
                    pil_224 = Image.fromarray(reinhard.transform(np.asarray(pil_224)))
                cached.append(pil_224)
            self._cached_pils = cached
        self._fallback_transform = build_modality_transforms(modality=modality, is_train=is_train, image_size=image_size)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        if self._cached_pils is not None:
            x = self.tensor_transform(self._cached_pils[idx])
        else:
            with Image.open(row["image_path"]) as img:
                x = self._fallback_transform(img.convert("RGB"))
        y = self.class_to_idx[str(row["research_class"])]
        return x, y


def _fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Optimize scalar temperature scaling on validation logits to calibrate probabilities."""
    if len(logits) < 4:
        return 1.0
    temp = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS([temp], lr=0.05, max_iter=40)
    criterion = torch.nn.CrossEntropyLoss()

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(logits / temp.clamp(min=0.1, max=10.0), targets)
        loss.backward()
        return loss

    try:
        optimizer.step(_closure)
        return float(temp.clamp(min=0.1, max=10.0).item())
    except Exception:
        return 1.0


def train_single_model(
    cohort_csv: Path,
    architecture: str = "baseline_cnn",
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    pretrained: bool = True,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    cfg = get_config()
    t_cfg = cfg.get("training", {})
    set_seed(int(t_cfg.get("seed", 42)))

    hw = detect_hardware()
    device = torch.device(hw["device"])
    use_amp = bool(hw["recommended_amp"] and device.type == "cuda")
    bs = batch_size or int(hw["recommended_batch_size"])
    n_epochs = epochs or int(t_cfg.get("epochs", 12))
    learning_rate = lr or float(t_cfg.get("learning_rate", 3e-4))
    patience = int(t_cfg.get("early_stopping_patience", 4))

    df = pd.read_csv(cohort_csv)
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    if val_df.empty:
        val_df = train_df.copy()

    organ = str(df["organ"].iloc[0])
    modality = str(df["modality"].iloc[0])
    cohort_name = f"{organ}_{modality}"

    classes = sorted(df["research_class"].astype(str).unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    train_ds = CohortImageDataset(train_df, class_to_idx, modality=modality, is_train=True)
    val_ds = CohortImageDataset(val_df, class_to_idx, modality=modality, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=min(bs, max(1, len(train_ds))), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=min(bs, max(1, len(val_ds))), shuffle=False, num_workers=0)

    model = create_model(architecture, num_classes=len(classes), pretrained=pretrained).to(device)
    train_targets = [class_to_idx[str(c)] for c in train_df["research_class"]]
    class_weights = compute_class_weights(train_targets, num_classes=len(classes)).to(device)
    criterion = build_loss(t_cfg.get("loss", "focal_weighted"), class_weights=class_weights, gamma=float(t_cfg.get("focal_gamma", 2.0)))

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=float(t_cfg.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = (output_dir or (PROJECT_ROOT / "checkpoints")) / cohort_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{architecture}_best.pt"

    best_score = -1.0
    no_improve = 0
    history: list[dict[str, float]] = []
    best_val_logits = None
    best_val_targets = None
    energy_scores_in_dist: list[float] = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(y)

        scheduler.step()
        train_loss = running_loss / max(1, len(train_ds))

        model.eval()
        val_loss = 0.0
        all_logits = []
        all_targets = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_loss += float(criterion(logits, y).item()) * len(y)
                all_logits.append(logits.cpu())
                all_targets.append(y.cpu())

        val_loss /= max(1, len(val_ds))
        cat_logits = torch.cat(all_logits, dim=0)
        cat_targets = torch.cat(all_targets, dim=0)
        preds = cat_logits.argmax(dim=1).numpy()
        y_true = cat_targets.numpy()

        macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
        bal_acc = float(balanced_accuracy_score(y_true, preds))
        score = 0.6 * macro_f1 + 0.4 * bal_acc

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_macro_f1": round(macro_f1, 4),
                "val_balanced_acc": round(bal_acc, 4),
            }
        )

        if score >= best_score:
            best_score = score
            no_improve = 0
            best_val_logits = cat_logits
            best_val_targets = cat_targets
            # Compute energy-based OOD reference on validation set: E(x) = -logsumexp(logits)
            energies = (-torch.logsumexp(cat_logits, dim=1)).numpy().tolist()
            energy_scores_in_dist = energies

            torch.save(
                {
                    "architecture": architecture,
                    "cohort": cohort_name,
                    "organ": organ,
                    "modality": modality,
                    "classes": classes,
                    "class_to_idx": class_to_idx,
                    "model_state_dict": model.state_dict(),
                    "best_val_macro_f1": macro_f1,
                    "best_val_balanced_acc": bal_acc,
                    "ood_energy_p95": float(np.percentile(energy_scores_in_dist, 95)) if energy_scores_in_dist else 0.0,
                    "temperature": 1.0,
                    "history": history,
                },
                best_ckpt,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping %s on %s at epoch %d", architecture, cohort_name, epoch)
                break

    # Temperature scaling calibration on validation logits
    if best_val_logits is not None and best_val_targets is not None and best_ckpt.exists():
        temp = _fit_temperature(best_val_logits, best_val_targets)
        payload = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        payload["temperature"] = round(temp, 4)
        torch.save(payload, best_ckpt)

    result = {
        "cohort": cohort_name,
        "architecture": architecture,
        "device": str(device),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "classes": classes,
        "best_val_score": round(best_score, 4),
        "checkpoint_path": str(best_ckpt),
        "history": history,
    }
    logger.info("Trained %s on %s -> best_val_score=%.4f", architecture, cohort_name, best_score)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train pathology classification models")
    parser.add_argument("--cohort", type=str, default=None, help="Cohort name (e.g., breast_cytology)")
    parser.add_argument("--models", nargs="+", default=["baseline_cnn", "resnet50", "efficientnet_b0", "densenet121"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    splits_dir = PROJECT_ROOT / "data" / "splits"
    split_files = sorted(splits_dir.glob("*_splits.csv"))
    if args.cohort:
        split_files = [splits_dir / f"{args.cohort}_splits.csv"]

    results = []
    for sf in split_files:
        if not sf.exists():
            continue
        for arch in args.models:
            res = train_single_model(
                sf,
                architecture=arch,
                epochs=args.epochs,
                batch_size=args.batch_size,
                pretrained=not args.no_pretrained,
            )
            results.append(res)

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "training_summary.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
