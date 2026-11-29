"""Opt-in partial Swin fine-tuning; no code executes at import time.

Call ``train_swin(config, train_loader, validation_loader, ...)`` only after
approval. Loaders must yield dicts containing pixel_values [B,3,224,224] and
labels [B] (integer 0 or 1), with deterministic, unaugmented validation data.
Pass only development splits: this module deliberately has no test evaluator.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import random
import uuid


class ThyroidImageDataset:
    """Read images lazily and preserve sample IDs in loader order.

    The processor must be the one saved with the chosen model revision. Patient
    identifiers are not generated here. This dataset never writes image files.
    """
    def __init__(self, frame, processor, *, augment=False):
        required = {"sample_id", "filepath", "label"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing dataset columns: {sorted(missing)}")
        self.rows = frame.reset_index(drop=True).copy()
        if self.rows["sample_id"].isna().any() or self.rows["sample_id"].duplicated().any():
            raise ValueError("sample_id values must be present and unique")
        if self.rows["label"].isna().any() or not set(self.rows["label"].unique()).issubset({0, 1}):
            raise ValueError("Labels must be 0 or 1")
        self.processor, self.augment = processor, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image
        row = self.rows.iloc[index]
        try:
            with Image.open(row["filepath"]) as image:
                image = image.convert("RGB")
                if self.augment:
                    # Small train-only rotation and translation; validate clinically.
                    angle = random.uniform(-5.0, 5.0)
                    dx = int(random.uniform(-0.02, 0.02) * image.width)
                    dy = int(random.uniform(-0.02, 0.02) * image.height)
                    image = image.rotate(angle, resample=Image.Resampling.BILINEAR,
                                         translate=(dx, dy), fillcolor=0)
                pixels = self.processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Could not process sample ID {row['sample_id']!r}") from exc
        return {"pixel_values": pixels, "labels": int(row["label"]),
                "sample_id": str(row["sample_id"])}


def prepare_dataloaders(train_frame, validation_frame, processor, *, batch_size=4,
                        seed=42, group_column=None, augment_train=False):
    """Construct development loaders and reject known overlaps.

    ``group_column`` must contain verified patient/study or duplicate-component
    IDs. If absent, patient separation cannot be inferred and callers must mark
    their result exploratory. Group overlap checks do not establish provenance.
    This function does not download the processor or initiate training.
    """
    import torch
    from torch.utils.data import DataLoader
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    train = ThyroidImageDataset(train_frame, processor, augment=augment_train)
    val = ThyroidImageDataset(validation_frame, processor, augment=False)
    for column in ("sample_id", "filepath", "sha256", "duplicate_group_id"):
        if column in train.rows and column in val.rows:
            left, right = train.rows[column], val.rows[column]
            if set(left.dropna().astype(str)) & set(right.dropna().astype(str)):
                raise ValueError(f"Training and validation overlap in {column}")
    if group_column is not None:
        if group_column not in train.rows or group_column not in val.rows:
            raise ValueError("Verified grouping column is absent from one split")
        if train.rows[group_column].isna().any() or val.rows[group_column].isna().any():
            raise ValueError("Grouping column contains missing values")
        if set(train.rows[group_column].astype(str)) & set(val.rows[group_column].astype(str)):
            raise ValueError("Training and validation share a group")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0,
                              pin_memory=torch.cuda.is_available(), generator=generator)
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0,
                            pin_memory=torch.cuda.is_available())
    return train_loader, val_loader


def extract_swin_features(model, loader, device):
    """Return ordered IDs, labels and mean-pooled 768-D Swin features.

    Caller must supply an already loaded, trusted model and processor; no model
    download occurs here. Sample IDs travel with each batch, even if shuffled.
    """
    import numpy as np
    import torch
    model.eval()
    ids, labels, features = [], [], []
    with torch.no_grad():
        for batch in loader:
            outputs = model(pixel_values=batch["pixel_values"].to(device))
            tokens = outputs.last_hidden_state
            if tokens.ndim != 3 or tokens.shape[-1] != 768:
                raise ValueError("Expected Swin hidden states [batch, tokens, 768]")
            vectors = tokens.mean(dim=1)
            batch_ids = [str(x) for x in batch["sample_id"]]
            batch_labels = batch["labels"].cpu().numpy()
            if len(batch_ids) != len(batch_labels) or len(batch_ids) != len(vectors):
                raise ValueError("Feature, label and ID batch lengths differ")
            ids.extend(batch_ids)
            labels.extend(batch_labels.tolist())
            features.append(vectors.cpu().numpy())
    if not features:
        raise ValueError("Feature loader is empty")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs in feature output")
    return {"sample_id": np.asarray(ids), "labels": np.asarray(labels, dtype=int),
            "features": np.concatenate(features, axis=0)}


@dataclass(frozen=True)
class SwinConfig:
    enable_training: bool = False
    checkpoint: str = "microsoft/swin-tiny-patch4-window7-224"
    revision: str | None = None  # Supply a reviewed, immutable Hub commit.
    output_root: str = "thyroid_runs"
    epochs: int = 25
    patience: int = 5
    backbone_lr: float = 1e-5
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    gradient_accumulation: int = 4
    warmup_fraction: float = 0.05
    max_grad_norm: float = 1.0
    use_amp: bool = True
    class_weighted: bool = False
    seed: int = 42
    head_only_epochs: int = 0
    threshold_objective: str = "f1"


def _validate_config(config: SwinConfig) -> None:
    if not config.enable_training:
        raise RuntimeError("Training is disabled. Set enable_training=True only after explicit approval.")
    if not config.revision:
        raise ValueError("Provide a verified immutable pretrained-model revision before training.")
    if config.epochs < 1 or config.patience < 1 or config.gradient_accumulation < 1:
        raise ValueError("epochs, patience and gradient_accumulation must be positive")
    if not 0 <= config.head_only_epochs < config.epochs:
        raise ValueError("head_only_epochs must be nonnegative and less than epochs")
    if not 0 <= config.warmup_fraction < 1:
        raise ValueError("warmup_fraction must be in [0, 1)")
    if config.backbone_lr <= 0 or config.head_lr <= 0 or config.weight_decay < 0:
        raise ValueError("invalid optimizer settings")
    if config.threshold_objective not in {"f1", "balanced_accuracy"}:
        raise ValueError("threshold_objective must be f1 or balanced_accuracy")


def select_validation_threshold(labels, probabilities, objective="f1"):
    """Select on validation only; ties choose the higher, more conservative threshold."""
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, f1_score
    y = np.asarray(labels, dtype=int).reshape(-1)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(y) != len(p) or not len(y) or set(np.unique(y)) != {0, 1}:
        raise ValueError("validation labels must contain both classes and match probabilities")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must be finite and between 0 and 1")
    if objective not in {"f1", "balanced_accuracy"}:
        raise ValueError("unknown threshold objective")
    score_fn = (lambda pred: f1_score(y, pred, zero_division=0)) if objective == "f1" else (
        lambda pred: balanced_accuracy_score(y, pred))
    # Keep thresholds in [0, 1] to match the evaluator's contract.
    candidates = np.unique(np.r_[0., p, 1.])
    best = max((float(score_fn(p >= t)), float(t)) for t in candidates)
    return {"threshold": best[1], "objective": objective, "validation_score": best[0]}


def configure_trainable_layers(model):
    """Freeze all but final Swin stage, final layer norm, and classification head."""
    try:
        stages = model.swin.encoder.layers
        final_norm = model.swin.layernorm
        classifier = model.classifier
    except AttributeError as exc:
        raise RuntimeError("Unexpected Transformers Swin layout; inspect version and model architecture.") from exc
    if not len(stages):
        raise RuntimeError("Swin encoder has no stages")
    for p in model.parameters():
        p.requires_grad = False
    for module in (stages[-1], final_norm, classifier):
        for p in module.parameters():
            p.requires_grad = True
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not names or not any(n.startswith("classifier.") for n in names):
        raise RuntimeError("No trainable classifier parameters detected")
    return names


def train_swin(config: SwinConfig, train_loader, validation_loader, *, train_labels,
               manifest_sha256: str, split_description: str):
    """Train on development data. Caller supplies validated, group-separated loaders.

    Training is opt-in; downloads occur only inside this function. ``train_labels``
    must represent the training fold only. ``manifest_sha256`` and a non-sensitive
    ``split_description`` document the split. No test set is accepted or evaluated.
    Returns a new unique run directory and training history.
    """
    _validate_config(config)  # before imports, downloads, output directories or GPU use
    if not manifest_sha256 or len(manifest_sha256) != 64 or any(
            c not in "0123456789abcdefABCDEF" for c in manifest_sha256):
        raise ValueError("manifest_sha256 must be a valid SHA-256 hex digest")
    if not split_description.strip():
        raise ValueError("Provide a non-sensitive split description")
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import (AutoImageProcessor, SwinForImageClassification,
                              get_cosine_schedule_with_warmup)

    y_train = np.asarray(train_labels, dtype=int).reshape(-1)
    counts = np.bincount(y_train, minlength=2) if len(y_train) and (y_train >= 0).all() else []
    if len(counts) != 2 or min(counts) == 0:
        raise ValueError("training fold must contain labels 0 and 1 only")
    if not len(train_loader) or not len(validation_loader):
        raise ValueError("training and validation loaders must be nonempty")
    random.seed(config.seed); np.random.seed(config.seed); torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(config.checkpoint, revision=config.revision)
    model = SwinForImageClassification.from_pretrained(
        config.checkpoint, revision=config.revision, num_labels=2,
        ignore_mismatched_sizes=True, id2label={0: "benign", 1: "malignant"},
        label2id={"benign": 0, "malignant": 1}).to(device)
    trainable_names = configure_trainable_layers(model)
    backbone = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("classifier.")]
    head = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("classifier.")]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": config.backbone_lr},
                                   {"params": head, "lr": config.head_lr}],
                                  weight_decay=config.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / config.gradient_accumulation)
    total_steps = config.epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * config.warmup_fraction), total_steps)
    amp = bool(config.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weights = None
    if config.class_weighted:
        weights = torch.tensor(len(y_train) / (2.0 * counts), dtype=torch.float32, device=device)
    run = Path(config.output_root) / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:10])
    run.mkdir(parents=True, exist_ok=False)
    provenance = {"config": asdict(config), "manifest_sha256": manifest_sha256,
                  "split_description": split_description, "train_class_counts": counts.tolist(),
                  "device": str(device), "torch_version": torch.__version__,
                  "cuda_version": torch.version.cuda, "trainable_parameters": trainable_names,
                  "selection": "validation ROC-AUC; threshold selected on validation only"}
    (run / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    processor.save_pretrained(run / "processor")
    best_auc, best_epoch, stale, history = -math.inf, 0, 0, []

    def checked_batch(batch):
        x, y = batch["pixel_values"].to(device), batch["labels"].to(device).long()
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 224, 224) or y.ndim != 1 or len(x) != len(y):
            raise ValueError("Expected pixel_values [B,3,224,224] and labels [B]")
        if not torch.all((y == 0) | (y == 1)):
            raise ValueError("Labels must be 0 or 1")
        return x, y

    for epoch in range(1, config.epochs + 1):
        # Set gradients to None for the first-stage warmup; optimizer groups remain stable.
        for p in backbone: p.requires_grad = epoch > config.head_only_epochs
        model.train(); optimizer.zero_grad(set_to_none=True)
        train_loss_sum, train_count = 0.0, 0
        group_samples = 0
        for step, batch in enumerate(train_loader, 1):
            x, y = checked_batch(batch)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(pixel_values=x).logits
                if tuple(logits.shape) != (len(y), 2): raise ValueError("Expected logits [B,2]")
                loss = torch.nn.functional.cross_entropy(logits, y, weight=weights, reduction="sum")
            scaler.scale(loss).backward()
            group_samples += len(y); train_count += len(y); train_loss_sum += float(loss.detach())
            if step % config.gradient_accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                for p in model.parameters():
                    if p.grad is not None: p.grad.div_(group_samples)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                old_scale = scaler.get_scale()
                scaler.step(optimizer); scaler.update()
                if not amp or scaler.get_scale() >= old_scale: scheduler.step()
                optimizer.zero_grad(set_to_none=True); group_samples = 0
        model.eval(); val_loss_sum, val_count, labels, probs = 0.0, 0, [], []
        with torch.no_grad():
            for batch in validation_loader:
                x, y = checked_batch(batch)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(pixel_values=x).logits
                    if tuple(logits.shape) != (len(y), 2): raise ValueError("Expected logits [B,2]")
                    loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
                val_loss_sum += float(loss); val_count += len(y)
                labels.extend(y.cpu().tolist()); probs.extend(torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist())
        if set(labels) != {0, 1}: raise ValueError("Validation fold must contain both classes")
        auc = float(roc_auc_score(labels, probs))
        record = {"epoch": epoch, "train_loss": train_loss_sum / train_count,
                  "validation_loss": val_loss_sum / val_count, "validation_auc": auc,
                  "learning_rates": [g["lr"] for g in optimizer.param_groups]}
        history.append(record)
        (run / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if auc > best_auc:
            best_auc, best_epoch, stale = auc, epoch, 0
            selection = select_validation_threshold(labels, probs, config.threshold_objective)
            selection.update({"epoch": epoch, "validation_auc": auc})
            checkpoint_dir = run / f"epoch_{epoch:03d}"
            checkpoint_dir.mkdir(exist_ok=False)
            model.save_pretrained(checkpoint_dir, safe_serialization=True)
            # Trusted training state only; never load untrusted pickle-based checkpoints.
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch,
                        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
                       checkpoint_dir / "training_state.pt")
            (checkpoint_dir / "validation_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
            (run / "best_checkpoint.json").write_text(json.dumps({"path": checkpoint_dir.name, **selection}, indent=2), encoding="utf-8")
        else:
            stale += 1
            if stale >= config.patience: break
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="train")
        axes[0].plot([r["epoch"] for r in history], [r["validation_loss"] for r in history], label="validation")
        axes[0].set_title("Loss"); axes[0].legend()
        axes[1].plot([r["epoch"] for r in history], [r["validation_auc"] for r in history])
        axes[1].set_title("Validation ROC-AUC"); fig.tight_layout()
        fig.savefig(run / "history.png"); plt.close(fig)
    except ImportError:
        pass  # History remains available as JSON.
    return {"run_dir": str(run), "best_epoch": best_epoch, "best_validation_auc": best_auc, "history": history}
