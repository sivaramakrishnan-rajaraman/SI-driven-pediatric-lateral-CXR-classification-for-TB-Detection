"""Training, fold diagnostics and explicitly selected-checkpoint inference.

Configure generic paths through the command line. Importing this module does not
train a model, seed an experiment, create outputs or select a checkpoint.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import io
import logging
import os
import random
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.patches import ConnectionPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import (
    auc, balanced_accuracy_score, classification_report, cohen_kappa_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.metrics import auc as sk_auc
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchmetrics.classification import Accuracy, F1Score

CONFIG = {
    "model": "dpn68_new", "img_size": 224, "batch_size": 64,
    "num_workers": 2, "dropout": 0.3, "num_classes": 2,
    "pin_memory": True, "lr": 5e-5, "max_epochs": 64,
    "patience": 10, "balance": True, "n_splits": 5,
    "output_dir": "path/to/physical/split/root",
    "test_dir": "path/to/test/directory",
    "cmap": "Greens", "alpha": 0.85, "text_color": "black",
    "text_font_size": 38, "xt_label_rotation": 0,
    "xt_label_size": 22, "yt_label_size": 22,
    "xlabel_font_size": 26, "ylabel_font_size": 26,
    "title_font_size": 14, "font_size": 12,
}
OUTPUT_DIR = Path(CONFIG["output_dir"])
TEST_DIR = Path(CONFIG["test_dir"])
MODEL_NAME = CONFIG["model"]
PLOT_LABELS = ["Normal", "TB"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LOG = logging.getLogger(__name__)

def set_seed(seed):
    """
    Set the random seed and enable A100‐optimized performance settings.
    """
    # 1. Python random
    random.seed(seed)
    # 2. NumPy
    np.random.seed(seed)
    # 3. PyTorch (CPU and GPU)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 4. Enable TF32 for float32 matmuls on A100 (max throughput, minimal precision loss)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('medium')

    # 5. Enable cuDNN autotuner for best convolution kernels on A100
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class CXRDataset(Dataset):
    """
    - Train/Val: returns (image, label)
    - Test:      returns (image, label, filename) when return_paths=True
    """
    def __init__(
        self,
        file_paths: List[Path],
        labels: List[int],
        transform: Optional[A.Compose] = None,
        return_paths: bool = False
    ) -> None:
        assert len(file_paths) == len(labels), "file_paths and labels must align"
        self.file_paths  = file_paths
        self.labels      = labels
        self.transform   = transform
        self.return_paths = return_paths

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Union[Tuple[torch.Tensor, int],
                                             Tuple[torch.Tensor, int, str]]:
        # always read as grayscale and expand to 3-channel RGB for pretrained backbones
        img = cv2.imread(str(self.file_paths[idx]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {self.file_paths[idx]}")
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        if self.transform is not None:
            img = self.transform(image=img)["image"]

        y = int(self.labels[idx])
        if self.return_paths:
            return img, y, self.file_paths[idx].name
        return img, y

class DataModule(pl.LightningDataModule):
    def __init__(self, h: Dict, fold_idx: Optional[int] = None) -> None:
        super().__init__()
        self.h = h
        self.fold_idx = fold_idx

        # Class definitions (index 1 == 'normal_not' == positive)
        self.class_names  = ["normal", "normal_not"]
        self.class_to_idx = {n: i for i, n in enumerate(self.class_names)}
        print(f"[DataModule] Class to index mapping: {self.class_to_idx}")

        # ---- Transforms ----
        size = int(h["img_size"])
        # Train (with CLAHE)
        self.train_transform = A.Compose([
            A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
            A.Resize(size, size, interpolation=cv2.INTER_AREA),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
        # Val/Test (no augmentation)
        self.val_transform = A.Compose([
            A.Resize(size, size, interpolation=cv2.INTER_AREA),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
        self.test_transform = self.val_transform

        # DataLoader args (avoid persistent_workers when num_workers == 0)
        num_workers = int(h["num_workers"])
        self.loader_args = dict(
            batch_size=int(h["batch_size"]),
            num_workers=num_workers,
            pin_memory=bool(h["pin_memory"]),
            persistent_workers=bool(num_workers > 0),
            prefetch_factor=2 if num_workers > 0 else None,
            drop_last=False
        )
        # torch DataLoader disallows None prefetch_factor; remove key if None
        if self.loader_args["prefetch_factor"] is None:
            self.loader_args.pop("prefetch_factor")

        # Expose test filenames for downstream alignment (filled in setup)
        self.test_filenames: List[str] = []

    def _make_split(self, base: Path, split: str) -> Tuple[List[Path], List[int]]:
        """
        Reads images from either:
          - base/<split>/<class>/   when split is non-empty, or
          - base/<class>/           when split == "".
        Ensures a deterministic, filename-sorted order across classes.
        """
        fps, labs = [], []
        for cls in self.class_names:
            folder = (base / split / cls) if split else (base / cls)
            if not folder.exists():
                continue
            imgs: List[Path] = []
            for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
                imgs.extend(folder.glob(ext))
            # sort deterministically by filename
            imgs = sorted(imgs, key=lambda p: p.name.lower())
            fps.extend(imgs)
            labs.extend([self.class_to_idx[cls]] * len(imgs))
        # final global sort by filename to make cross-class order stable as well
        if fps:
            order = np.argsort([p.name.lower() for p in fps])
            fps = [fps[i] for i in order]
            labs = [labs[i] for i in order]
        return fps, labs

    def setup(self, stage: Optional[str] = None) -> None:
        # ---- Train/Val for cross-validation ----
        if self.fold_idx is not None:
            base = Path(self.h["output_dir"]) / f"fold_{self.fold_idx}"
            tr_fps, tr_labs = self._make_split(base, "train")
            vl_fps, vl_labs = self._make_split(base, "val")

            if self.h.get("balance", False) and len(tr_labs) > 0:
                counts = np.bincount(tr_labs, minlength=len(self.class_names))
                weights = (1.0 / np.maximum(counts, 1))[np.array(tr_labs)]
                weights = torch.as_tensor(weights, dtype=torch.double)
                self.train_sampler = WeightedRandomSampler(
                    weights, num_samples=len(weights), replacement=True
                )
                print("[DataModule] Using WeightedRandomSampler to correct class-imbalance")
            else:
                self.train_sampler = None
                print("[DataModule] Using standard shuffling (no imbalance correction)")

            self.train_dataset = CXRDataset(tr_fps, tr_labs, transform=self.train_transform, return_paths=False)
            self.val_dataset   = CXRDataset(vl_fps, vl_labs, transform=self.val_transform,   return_paths=False)
        else:
            self.train_dataset = None
            self.val_dataset   = None
            self.train_sampler = None
            print("[DataModule] Skipping train/val setup (fold_idx is None)")

        # ---- Always build TEST (shared across all ensemble members) ----
        td = Path(self.h["test_dir"])
        ts_fps, ts_labs = self._make_split(td, "")
        if not ts_fps:
            ts_fps, ts_labs = self._make_split(td, "test")
        self.test_dataset = CXRDataset(ts_fps, ts_labs, transform=self.test_transform, return_paths=True)
        self.test_filenames = [p.name for p in ts_fps]
        print(f"[DataModule] Test set: {len(ts_fps)} samples")

    def train_dataloader(self):
        if self.train_dataset is None:
            return None
        if self.train_sampler is not None:
            return DataLoader(
                self.train_dataset,
                sampler=self.train_sampler,
                shuffle=False,
                **self.loader_args
            )
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            **self.loader_args
        )

    def val_dataloader(self):
        if self.val_dataset is None:
            return None
        return DataLoader(
            self.val_dataset,
            shuffle=False,
            **self.loader_args
        )

    def test_dataloader(self):
        # returns (image, label, filename) batches
        return DataLoader(
            self.test_dataset,
            shuffle=False,
            **self.loader_args
        )

class _ConvSpy:
    def __init__(self) -> None:
        self.records: List[Tuple[str, nn.Module, Tuple[int, int, int, int]]] = []  # (name, mod, out.shape)
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []

    def hook(self, name: str, mod: nn.Conv2d):
        def _h(m, x, y):
            if isinstance(y, torch.Tensor) and y.ndim == 4:
                self.records.append((name, mod, tuple(y.shape)))
        return _h

    def attach(self, module: nn.Module) -> None:
        for n, m in module.named_modules():
            if isinstance(m, nn.Conv2d):
                self.hooks.append(m.register_forward_hook(self.hook(n, m)))

    def detach(self) -> None:
        for h in self.hooks:
            try:
                h.remove()
            except Exception:
                pass
        self.hooks.clear()

def _discover_laststage_conv_k(backbone: nn.Module, img_size: int) -> Tuple[Optional[nn.Conv2d], Optional[Tuple[int, int]]]:
    """
    Returns (last_conv_in_final_stage, kernel_size) if any Conv2d writes the final stage map; else (None, None).
    We run on CPU with a 1x3xH×W dummy input to avoid GPU binding during Lightning __init__.
    """
    spy = _ConvSpy()
    spy.attach(backbone)

    with torch.no_grad():
        x = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
        feats = backbone(x)  # timm features_only → list[tensor]
        if isinstance(feats, (list, tuple)):
            last = feats[-1]
        else:
            last = feats
        last_hw = tuple(last.shape[-2:])

    spy.detach()

    # keep convs that produced tensors with same H,W as final map
    same_hw: List[Tuple[str, nn.Module, Tuple[int, int, int, int]]] = []
    for (n, m, shp) in spy.records:
        if tuple(shp[-2:]) == last_hw:
            same_hw.append((n, m, shp))

    if not same_hw:
        return None, None

    # execution order ~ records order → take the last one
    _, last_conv, _ = same_hw[-1]
    k = last_conv.kernel_size if isinstance(last_conv.kernel_size, tuple) else (last_conv.kernel_size, last_conv.kernel_size)
    return last_conv, (int(k[0]), int(k[1]))

class TBModel(pl.LightningModule):
    """
    Cleaned version of your TBModel that supports ONLY:
      - h['model'] == 'dpn68_new'  (mapped to timm id 'dpn68.mx_in1k', features_only=True)

    The backbone path, optional post3x3, and head are identical to the original dpn68_new branch.
    """
    def __init__(self, h: Dict):
        super().__init__()
        self.h: Dict = h
        self.save_hyperparameters('h')

        name: str = h["model"]
        img_size: int = int(h["img_size"])
        drop_rate: float = float(h["dropout"])
        num_classes: int = int(h["num_classes"])
        self.num_classes = num_classes

        # ------------------ 1) Backbone (DPN-68 only) ------------------
        self.is_transformer: bool = False

        if name != "dpn68_new":
            raise ValueError(f"Unsupported model '{name}'. This cleaned module supports only 'dpn68_new'.")

        timm_id = "dpn68.mx_in1k"
        base = timm.create_model(timm_id, pretrained=True, features_only=True)
        self.backbone = base
        feat_dim = base.feature_info[-1]["num_chs"]

        # Discover the last conv that writes the final stage map; if not 3×3 → add one
        last_conv, k = _discover_laststage_conv_k(self.backbone, img_size)
        need_3x3 = (k is None) or (k != (3, 3))
        if need_3x3:
            self.post3x3 = nn.Sequential(
                nn.Conv2d(feat_dim, feat_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(feat_dim),
                nn.SiLU(inplace=True),
            )
        else:
            self.post3x3 = nn.Identity()

        # ------------------ 2) Head (unchanged) ------------------
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # (B, C, H, W) → (B, C, 1, 1)
            nn.Flatten(),             # → (B, C)
            nn.Dropout(drop_rate),
            nn.Linear(feat_dim, num_classes),
        )

        # ------------------ 3) Metrics (unchanged) ------------------
        self.train_acc = Accuracy(task="multiclass", num_classes=num_classes, average="macro")
        self.val_acc = Accuracy(task="multiclass", num_classes=num_classes, average="macro")
        self.train_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")
        self.val_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        if isinstance(feats, (list, tuple)):
            feats = feats[-1]
        feats = self.post3x3(feats)
        logits = self.head(feats)
        return logits

    @staticmethod
    def _nll_from_onehot_logits(logits: torch.Tensor, labels_oh: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        return -(labels_oh * logp).sum(dim=1).mean()

    def training_step(self, batch, batch_idx):
        imgs, labels = batch
        if labels.ndim == 1:
            labels_oh = F.one_hot(labels, num_classes=self.num_classes).float()
        else:
            labels_oh = labels.float()
        logits = self(imgs)
        loss = self._nll_from_onehot_logits(logits, labels_oh)
        preds = logits.argmax(dim=1)
        tgt = labels_oh.argmax(dim=1)
        self.log("train_loss", loss, on_epoch=True, prog_bar=True)
        self.log("train_acc", self.train_acc(preds, tgt), on_epoch=True, prog_bar=True)
        self.log("train_f1", self.train_f1(preds, tgt), on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        imgs, labels = batch
        if labels.ndim == 1:
            labels_oh = F.one_hot(labels, num_classes=self.num_classes).float()
        else:
            labels_oh = labels.float()
        logits = self(imgs)
        loss = self._nll_from_onehot_logits(logits, labels_oh)
        preds = logits.argmax(dim=1)
        tgt = labels_oh.argmax(dim=1)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log("val_acc", self.val_acc(preds, tgt), on_epoch=True, prog_bar=True)
        self.log("val_f1", self.val_f1(preds, tgt), on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.h.get("lr", 5e-5),
            weight_decay=1e-4,
        )
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.h.get("max_epochs", 64)
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}

class History(pl.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.train_losses, self.val_losses = [], []
        self.train_accs, self.val_accs = [], []

    def on_train_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        if "train_loss" in m:
            self.train_losses.append(m["train_loss"].item())
        if "train_acc" in m:
            self.train_accs.append(m["train_acc"].item())

    def on_validation_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        if "val_loss" in m:
            self.val_losses.append(m["val_loss"].item())
        if "val_acc" in m:
            self.val_accs.append(m["val_acc"].item())

def get_model_checkpoint_callback(h: Dict, fold: int) -> ModelCheckpoint:
    model_name = h["model"]
    ckpt_dir = os.path.join(h["output_dir"], f"fold_{fold}", model_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    filename_template = (
        f"{model_name}_fold{fold}_"
        "epoch{epoch:02d}_"
        "{val_loss:.4f}_{val_acc:.4f}"
    )

    return ModelCheckpoint(
        dirpath=ckpt_dir,
        filename=filename_template,
        save_top_k=1,
        verbose=True,
        monitor="val_loss",
        mode="min",
        save_last=False,
        save_weights_only=False,
        auto_insert_metric_name=False
    )

def _format_param_count(n: int) -> str:
    if n >= 1e6:  return f"{n/1e6:.2f}M"
    if n >= 1e3:  return f"{n/1e3:.2f}K"
    return str(n)

def _count_params(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, train

def _probe_backbone_last_writer(backbone: nn.Module, img_size: int) -> Tuple[str, Tuple[int,int,int,int], Tuple[int,int]]:
    """
    Run a CPU dummy forward to record all Conv2d writers; return the LAST one that writes the final feature map.
    Returns:
      (name, out_shape, kernel_tuple)
    Raises RuntimeError if none found.
    """
    records: List[Tuple[str, nn.Module, Tuple[int,int,int,int]]] = []
    hooks = []

    def _make_hook(name: str, m: nn.Conv2d):
        def _h(_m, _in, out):
            if isinstance(out, torch.Tensor) and out.ndim == 4:
                records.append((name, m, tuple(out.shape)))
        return _h

    for n, m in backbone.named_modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(_make_hook(n, m)))

    with torch.no_grad():
        x = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32, device="cpu")
        feats = backbone(x.cpu())
        last = feats[-1] if isinstance(feats, (list, tuple)) else feats
        last_hw = tuple(last.shape[-2:])  # (H, W)

    for h in hooks:
        try: h.remove()
        except: pass

    same_hw = [(n, m, shp) for (n, m, shp) in records if tuple(shp[-2:]) == last_hw]
    if not same_hw:
        raise RuntimeError("No Conv2d writer found for the final stage feature map.")
    name, mod, shp = same_hw[-1]
    k = mod.kernel_size if isinstance(mod.kernel_size, tuple) else (mod.kernel_size, mod.kernel_size)
    k = (int(k[0]), int(k[1]))
    return name, shp, k

def _summarize_inserted_3x3(model: TBModel) -> Tuple[bool, int, Tuple[int,int,int,int]]:
    """
    Returns:
      (inserted, param_count, weight_shape) where weight_shape is (C_out, C_in, 3, 3) if inserted else (0,0,0,0).
    """
    post = getattr(model, "post3x3", None)
    if isinstance(post, nn.Sequential) and len(post) > 0 and isinstance(post[0], nn.Conv2d):
        conv = post[0]
        bn   = post[1] if len(post) > 1 and isinstance(post[1], nn.BatchNorm2d) else None
        cout, cin, kh, kw = tuple(conv.weight.shape)
        # conv params
        p_conv = conv.weight.numel() + (conv.bias.numel() if conv.bias is not None else 0)
        # bn params (gamma, beta); running stats are buffers, not parameters
        p_bn = (bn.weight.numel() + bn.bias.numel()) if bn is not None else 0
        return True, int(p_conv + p_bn), (cout, cin, kh, kw)
    return False, 0, (0,0,0,0)

def plot_training_curves(
    train_losses,
    val_losses,
    train_accs=None,
    val_accs=None,
    save_path=None,
    figsize=(8, 6),
    train_color="C0",
    val_color="C1",
    alpha=0.8,
    xlabel_font_size=14,
    ylabel_font_size=14,
    title_font_size=16,
    legend_loc="upper right",
    font_size=12
):
    """
    Plots training & validation loss (and optionally accuracies) vs. epoch.
    Each curve uses its own epoch range so mismatched lengths (due to early stopping) won't error out.
    """
    train_epochs = range(1, len(train_losses) + 1)
    val_epochs   = range(1, len(val_losses) + 1)

    plt.figure(figsize=figsize)
    plt.plot(train_epochs, train_losses, label="Train Loss",
             color=train_color, alpha=alpha, linewidth=2)
    plt.plot(val_epochs, val_losses, label="Val Loss",
             color=val_color, alpha=alpha, linewidth=2)

    if (train_accs is not None) and (val_accs is not None):
        train_acc_epochs = range(1, len(train_accs) + 1)
        val_acc_epochs   = range(1, len(val_accs) + 1)
        plt.plot(train_acc_epochs, train_accs, label="Train Acc",
                 linestyle="--", color=train_color, linewidth=2)
        plt.plot(val_acc_epochs, val_accs, label="Val Acc",
                 linestyle="--", color=val_color, linewidth=2)

    plt.xlabel("Epoch", fontsize=xlabel_font_size)
    plt.ylabel("Value", fontsize=ylabel_font_size)
    plt.title("Training Curves", fontsize=title_font_size)
    plt.legend(loc=legend_loc, fontsize=font_size)
    plt.grid(True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=400)
        plt.close()
    else:
        plt.show()

def train_cv(h: Dict):
    """
    Cross-validated training on physical fold_i/train & fold_i/val folders.
    Prints model architecture, parameter counts, and CAM-relevant sanity checks
    BEFORE training each fold.
    """
    os.makedirs(h["output_dir"], exist_ok=True)
    histories = []

    for fold in range(h["n_splits"]):
        print(f"\n==== Starting training for Fold {fold} ====")

        # --- Data module
        dm = DataModule(h, fold_idx=fold)
        dm.setup()

        # Sanity check: count images actually seen from disk
        print(f" [Fold {fold}] Checking file counts in physical folders:")
        base_fold_dir = os.path.join(h["output_dir"], f"fold_{fold}")
        for root, dirs, files in os.walk(base_fold_dir):
            img_count = len([f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))])
            if img_count > 0:
                print(f"{root:<80} → {img_count} images")

        # --- Build model
        model = TBModel(h)

        # =========== NEW: print architecture & trainable params ===========
        print("\n-----------------------------------")
        print(f"[Fold {fold}] Model architecture:")
        print(model)  # full nn.Module tree
        total_p, train_p = _count_params(model)
        print(f"[Fold {fold}] Parameters: total={_format_param_count(total_p)}  "
              f"trainable={_format_param_count(train_p)}")

        # =========== NEW: CAM-relevant sanity checks printed once =========
        # 1) Was a 3×3 inserted? If yes, how many params?
        inserted, pcount, wshape = _summarize_inserted_3x3(model)
        if inserted:
            cout, cin, kh, kw = wshape
            print(f"[Fold {fold}] Inserted final 3×3 conv (Conv-BN-SiLU): "
                  f"weight_shape={wshape}  params={_format_param_count(pcount)}")
        else:
            print(f"[Fold {fold}] No extra 3×3 inserted (backbone already ends with a suitable 3×3).")

        # 2) What does the backbone itself end with (writer of the final feature map)?
        try:
            name, shp, k = _probe_backbone_last_writer(model.backbone, int(h["img_size"]))
            print(f"[Fold {fold}] Backbone last-stage writer: {name}  out={shp}  kernel={k}")
        except Exception as e:
            print(f"[Fold {fold}] WARNING: could not probe backbone last writer ({type(e).__name__}: {e})")

        print("-----------------------------------\n")

        # --- Callbacks
        hist_cb = History()
        es_cb   = EarlyStopping(monitor="val_loss", patience=h["patience"], mode="min", verbose=True)
        ckpt_cb = get_model_checkpoint_callback(h, fold)

        # --- Trainer
        trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            precision="bf16-mixed",
            max_epochs=h["max_epochs"],
            default_root_dir=h["output_dir"],
            callbacks=[es_cb, ckpt_cb, hist_cb],
            log_every_n_steps=30,
            enable_progress_bar=True
        )

        # --- Train
        trainer.fit(model, dm)

        # --- Save history handle
        histories.append(hist_cb)

        # --- Free GPU memory
        del model
        torch.cuda.empty_cache()

    return histories

def plot_all_curves(h: Dict, histories: List[History]) -> None:
    for fold_idx, hist in enumerate(histories):
        model_dir = os.path.join(h["output_dir"], f"fold_{fold_idx}", h["model"])
        os.makedirs(model_dir, exist_ok=True)
        save_path = os.path.join(model_dir, "training_curve.png")

        plot_training_curves(
            train_losses=hist.train_losses,
            val_losses=hist.val_losses,
            train_accs=hist.train_accs,
            val_accs=hist.val_accs,
            save_path=save_path,
            figsize=(8, 6),
            train_color=f"C{fold_idx*2}",
            val_color=f"C{fold_idx*2+1}",
            alpha=0.9,
            xlabel_font_size=14,
            ylabel_font_size=14,
            title_font_size=16,
            legend_loc="upper right",
            font_size=12
        )
        print(f"[INFO] Saved fold-{fold_idx} curves → {save_path}")

def plot_combined_curves(h: Dict, histories: List[History]) -> None:
    model_root = os.path.join(h["output_dir"], h["model"])
    os.makedirs(model_root, exist_ok=True)
    combined_path = os.path.join(model_root, f"combined_curves_{h['model']}.png")

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for fold_idx, hist in enumerate(histories):
        te = range(1, len(hist.train_losses) + 1)
        ax.plot(te, hist.train_losses,
                label=f"fold-{fold_idx} train",
                color=colors[fold_idx % len(colors)],
                linestyle='-')
        ve = range(1, len(hist.val_losses) + 1)
        ax.plot(ve, hist.val_losses,
                label=f"fold-{fold_idx} val",
                color=colors[fold_idx % len(colors)],
                linestyle='--')

    ax.set_xlabel("Epoch", fontsize=14)
    ax.set_ylabel("Loss", fontsize=14)
    ax.set_title(f"Combined Training & Validation Curves ({h['model']})", fontsize=16)
    ax.legend(loc="upper right", fontsize=12)
    plt.tight_layout()
    plt.savefig(combined_path, dpi=300)
    plt.close(fig)
    print(f"[INFO] Saved combined curves → {combined_path}")

def plot_confusion_pred_rows_true_cols(
    cm_pred_true: np.ndarray,
    classes: List[str],
    save_path: str | Path,
    figsize: Tuple[int, int] = (8, 6),
    cmap: str = "Greens",
    alpha: float = 0.85,
    xt_label_rotation: int = 0,
    xt_label_size: int = 22,
    yt_label_size: int = 22,
    xlabel_font_size: int = 26,
    ylabel_font_size: int = 26,
    text_color: str = "black",
    text_font_size: int = 38,
) -> None:
    """
    Plot confusion matrix with:
      - rows = predicted labels
      - cols = true labels
    Label order must match `classes` and your encoding:
      classes[0] = "Normal" (label 0)
      classes[1] = "TB"     (label 1)

    Expected layout:
      cm[0,0]=TN, cm[0,1]=FN
      cm[1,0]=FP, cm[1,1]=TP
    """
    cm = np.asarray(cm_pred_true, dtype=int)
    assert cm.shape == (2, 2), f"Expected (2,2), got {cm.shape}"

    fig, ax = plt.subplots(figsize=figsize)
    cax = ax.matshow(cm, cmap=cmap, alpha=alpha)
    fig.colorbar(cax)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(classes, rotation=xt_label_rotation, fontsize=xt_label_size)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(classes, fontsize=yt_label_size)

    # Match your reference: xlabel bottom, ylabel left
    ax.set_xlabel("True Label", fontsize=xlabel_font_size)
    ax.set_ylabel("Predicted Label", fontsize=ylabel_font_size)

    # Annotate cells
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, int(v), ha="center", va="center",
                color=text_color, fontsize=text_font_size)

    plt.tight_layout()
    save_path = str(save_path)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def inference_validation_with_curves(h: Dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_fold_records: List[Dict] = []
    roc_data: List[Dict] = []

    fold_colors      = ["red", "blue", "green", "orange", "brown"]
    fold_curve_alpha = 0.9
    fold_curve_lw    = 2
    mean_line_color  = "black"
    mean_line_lw     = 2
    axis_fontsize    = h["xlabel_font_size"]

    # safe autocast
    autocast_ctx = (
        (lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16))
        if device.type == "cuda"
        else (lambda: contextlib.nullcontext())
    )

    for fold in range(h["n_splits"]):
        # Model outputs folder for this fold
        fold_base = os.path.join(h["output_dir"], f"fold_{fold}", h["model"])
        if not os.path.isdir(fold_base):
            print(f"⚠️  Skipping fold {fold}: folder not found → {fold_base}")
            continue

        # 1) Find best val_loss checkpoint inside fold_base
        pattern = os.path.join(fold_base, f"{h['model']}_fold{fold}_epoch*_*.ckpt")
        ckpts = sorted(glob.glob(pattern))
        if not ckpts:
            print(f"⚠️  Skipping fold {fold}: no checkpoints in {fold_base}")
            continue

        best_loss = float("inf")
        best_ckpt: Optional[str] = None

        for path in ckpts:
            name = os.path.basename(path)
            m = re.match(rf".*_fold{fold}_epoch\d+_(\d+\.\d+)_\d+\.\d+\.ckpt$", name)
            if not m:
                continue
            loss_val = float(m.group(1))
            if loss_val < best_loss:
                best_loss, best_ckpt = loss_val, path

        if best_ckpt is None:
            print(f"⚠️  No valid checkpoint for fold {fold}")
            continue

        print(f"\n🎯 Fold {fold} validation inference")
        print(f"   → Best checkpoint: {os.path.basename(best_ckpt)}  (val_loss={best_loss:.4f})")

        # 2) Build validation dataloader from fold_{fold}/val/*
        val_normal_dir   = os.path.join(h["output_dir"], f"fold_{fold}", "val", "normal")
        val_tb_dir       = os.path.join(h["output_dir"], f"fold_{fold}", "val", "normal_not")

        val_normal_paths = sorted([p for p in glob.glob(os.path.join(val_normal_dir, "*")) if os.path.isfile(p)])
        val_tb_paths     = sorted([p for p in glob.glob(os.path.join(val_tb_dir, "*")) if os.path.isfile(p)])

        if (not val_normal_paths) and (not val_tb_paths):
            print(f"⚠️  Fold {fold} has no validation images.")
            continue

        # label 0=Normal, 1=TB (normal_not)
        val_paths  = np.array(val_normal_paths + val_tb_paths)
        val_labels = np.array([0]*len(val_normal_paths) + [1]*len(val_tb_paths), dtype=int)

        val_transform = A.Compose([
            A.Resize(h["img_size"], h["img_size"], interpolation=cv2.INTER_AREA),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

        val_dataset = CXRDataset(val_paths, val_labels, transform=val_transform)

        nw = int(h["num_workers"])
        loader_kwargs = dict(
            batch_size=int(h["batch_size"]),
            shuffle=False,
            num_workers=nw,
            pin_memory=bool(h["pin_memory"]),
            drop_last=False,
        )
        if nw > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 2

        val_loader = torch.utils.data.DataLoader(val_dataset, **loader_kwargs)

        # 3) Load model
        model = TBModel.load_from_checkpoint(best_ckpt, h=h)
        model.to(device)
        model.eval()

        # 4) Inference
        y_true: List[int] = []
        y_pred: List[int] = []
        y_score: List[float] = []

        with torch.inference_mode():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)

                with autocast_ctx():
                    logits = model(imgs)

                logits_fp32 = logits.float()
                probs_tb = torch.softmax(logits_fp32, dim=1)[:, 1].detach().cpu().numpy()
                preds = logits_fp32.argmax(dim=1).detach().cpu().numpy()

                y_score.extend(probs_tb.tolist())
                y_pred.extend(preds.astype(int).tolist())
                y_true.extend(labels.detach().cpu().numpy().astype(int).tolist())

        y_true_arr  = np.asarray(y_true, dtype=int)
        y_pred_arr  = np.asarray(y_pred, dtype=int)
        y_score_arr = np.asarray(y_score, dtype=float)

        # 5) Confusion matrix with your required orientation:
        # confusion_matrix gives rows=true, cols=pred => [[TN,FP],[FN,TP]]
        cm_true_pred = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).astype(int)
        # transpose => rows=pred, cols=true => [[TN,FN],[FP,TP]]
        cm_pred_true = cm_true_pred.T

        TN = int(cm_pred_true[0, 0])
        FN = int(cm_pred_true[0, 1])
        FP = int(cm_pred_true[1, 0])
        TP = int(cm_pred_true[1, 1])

        # 6) Scalar metrics
        bal_acc     = balanced_accuracy_score(y_true_arr, y_pred_arr)
        sensitivity = recall_score(y_true_arr, y_pred_arr, pos_label=1)  # TB recall
        specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
        precision   = precision_score(y_true_arr, y_pred_arr, pos_label=1)
        npv         = TN / (TN + FN) if (TN + FN) > 0 else 0.0
        fscore      = f1_score(y_true_arr, y_pred_arr, average="macro")
        mcc         = matthews_corrcoef(y_true_arr, y_pred_arr)
        kappa       = cohen_kappa_score(y_true_arr, y_pred_arr)
        youden_j    = sensitivity + specificity - 1.0

        print(f"   ▶️  Val BalAcc={bal_acc:.4f}, Sens(TB)={sensitivity:.4f}, Spec(Normal)={specificity:.4f}")

        # 7) ROC
        fpr, tpr, _ = roc_curve(y_true_arr, y_score_arr, pos_label=1)
        roc_auc_val = auc(fpr, tpr)
        roc_data.append({"fold": fold, "fpr": fpr, "tpr": tpr, "auc": roc_auc_val})

        # 8) Save fold outputs
        valinf_root = os.path.join(fold_base, "validation_inference")
        os.makedirs(valinf_root, exist_ok=True)

        cm_path = os.path.join(valinf_root, f"confusion_fold{fold}.png")
        plot_confusion_pred_rows_true_cols(
            cm_pred_true=cm_pred_true,
            classes=["Normal", "TB"],
            save_path=cm_path,
            figsize=(8, 6),
            cmap=h["cmap"],
            alpha=h["alpha"],
            xt_label_rotation=h["xt_label_rotation"],
            xt_label_size=h["xt_label_size"],
            yt_label_size=h["yt_label_size"],
            xlabel_font_size=h["xlabel_font_size"],
            ylabel_font_size=h["ylabel_font_size"],
            text_color=h["text_color"],
            text_font_size=h["text_font_size"],
        )
        print(f"   [INFO] Saved confusion matrix → {cm_path}")

        record = {
            "fold": fold,
            "TN": TN, "FP": FP, "FN": FN, "TP": TP,
            "balanced_accuracy": bal_acc,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": precision,
            "NPV": npv,
            "F_score": fscore,
            "MCC": mcc,
            "Cohen_Kappa": kappa,
            "Youden_J": youden_j,
            "roc_auc": roc_auc_val,
        }
        all_fold_records.append(record)

        metrics_path = os.path.join(valinf_root, f"metrics_fold{fold}.csv")
        pd.DataFrame([record]).to_csv(metrics_path, index=False)
        print(f"   [INFO] Saved per-fold validation metrics → {metrics_path}")

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 9) Combined outputs
    if not all_fold_records:
        print("⚠️  No validation metrics to save (no folds processed).")
        return

    combined_root = os.path.join(h["output_dir"], "validation_inference_summary", h["model"])
    os.makedirs(combined_root, exist_ok=True)

    all_out_path = os.path.join(combined_root, "all_folds_validation_metrics.csv")
    pd.DataFrame(all_fold_records).to_csv(all_out_path, index=False)
    print(f"\n✅ Saved all-fold validation metrics → {all_out_path}")

    stats = (
        pd.DataFrame(all_fold_records)
        .drop(columns=["fold", "TN", "FP", "FN", "TP"])
        .agg(["mean", "std"])
    )

    print("\nCross-Fold Summary Statistics  📊")
    for col in stats.columns:
        mu = float(stats.loc["mean", col])
        sd = float(stats.loc["std",  col])
        print(f"   • {col}: {mu:.4f} ± {sd:.4f}")

    # 10) ROC curves + mean ROC with inset
    mean_fpr = np.linspace(0.0, 1.0, 200)
    interp_tprs: List[np.ndarray] = []

    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    for idx, rd in enumerate(roc_data):
        ax_roc.plot(
            rd["fpr"], rd["tpr"],
            color=fold_colors[idx % len(fold_colors)],
            alpha=0.9, lw=2,
            label=f"fold-{rd['fold']}: AUC={rd['auc']:.4f}"
        )
        interp = np.interp(mean_fpr, rd["fpr"], rd["tpr"])
        interp[0] = 0.0
        interp_tprs.append(interp)

    mean_tpr = np.mean(np.vstack(interp_tprs), axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = auc(mean_fpr, mean_tpr)

    ax_roc.plot(
        mean_fpr, mean_tpr,
        color="black", lw=2, linestyle="--",
        label=f"Mean ROC: AUC={mean_auc:.4f}"
    )

    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.02])
    ax_roc.set_xlabel("False Positive Rate", fontsize=axis_fontsize)
    ax_roc.set_ylabel("True Positive Rate", fontsize=axis_fontsize)
    ax_roc.legend(loc="best", fontsize=h["font_size"])
    ax_roc.grid(False)
    plt.tight_layout()
    roc_fig_path = os.path.join(combined_root, "roc_validation_summary.png")
    fig_roc.savefig(roc_fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig_roc)
    print(f"\n✅ Saved Validation ROC curves plot → {roc_fig_path}")

    print("\n🎉 Validation inference + ROC plotting complete!")

def plot_confusion_pred_true(
    cm_pred_true: np.ndarray,
    classes: List[str],
    save_path: Union[str, Path],
    figsize: Tuple[int, int] = (8, 6),
    cmap: str = "Greens",
    alpha: float = 0.85,
    xt_label_rotation: int = 0,
    xt_label_size: int = 22,
    yt_label_size: int = 22,
    xlabel_font_size: int = 26,
    ylabel_font_size: int = 26,
    text_color: str = "black",
    text_font_size: int = 38,
) -> None:
    """
    Confusion matrix display contract (matches your reference image):

      - rows = Predicted label
      - cols = True label
      - class order = [0,1] = ["Normal","TB"]

    cm_pred_true must be:
      [[TN, FN],
       [FP, TP]]

    i.e.,
      cm[0,0] TN: Normal predicted Normal
      cm[0,1] FN: TB predicted Normal
      cm[1,0] FP: Normal predicted TB
      cm[1,1] TP: TB predicted TB
    """
    cm = np.asarray(cm_pred_true, dtype=int)
    if cm.shape != (2, 2):
        raise ValueError(f"Expected cm shape (2,2), got {cm.shape}")

    fig, ax = plt.subplots(figsize=figsize)
    cax = ax.matshow(cm, cmap=cmap, alpha=alpha)
    fig.colorbar(cax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(classes, rotation=xt_label_rotation, fontsize=xt_label_size)
    ax.set_yticklabels(classes, fontsize=yt_label_size)

    # Force the "reference" axis layout: x ticks bottom, y ticks left
    ax.xaxis.set_label_position("bottom")
    ax.xaxis.tick_bottom()

    ax.set_xlabel("True Label", fontsize=xlabel_font_size)
    ax.set_ylabel("Predicted Label", fontsize=ylabel_font_size)

    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, int(v), ha="center", va="center", color=text_color, fontsize=text_font_size)

    plt.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=300, bbox_inches="tight")
    plt.close(fig)

def print_and_save_model_summary(
    model: torch.nn.Module,
    device: torch.device,
    img_size: int,
    out_txt: Path,
) -> None:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    header = "\n".join(
        [
            "=" * 80,
            f"Model: {MODEL_NAME}",
            f"Device: {device.type}",
            f"Input size (C,H,W): (3, {img_size}, {img_size})",
            f"Total params:      {total_params:,}",
            f"Trainable params:  {trainable_params:,}",
            f"Frozen params:     {frozen_params:,}",
            "=" * 80,
        ]
    )
    print(header)

    table_text = ""
    try:
        from torchsummary import summary as ts_summary  # optional

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ts_summary(model, input_size=(3, img_size, img_size), device=("cuda" if device.type == "cuda" else "cpu"))
        table_text = buf.getvalue()
        print(table_text)
    except Exception as e:
        table_text = (
            "\n[torchsummary not available or failed]\n"
            "Falling back to parameter counts only.\n"
            f"Error: {e}\n"
        )
        print(table_text)

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(header + "\n" + table_text)

class LateralTestDataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, img_size: int) -> None:
        self.root = Path(root)
        self.img_size = int(img_size)

        normal_dir = self.root / "normal"
        tb_dir = self.root / "normal_not"

        normal_paths = sorted([p for p in normal_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])
        tb_paths = sorted([p for p in tb_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])

        self.paths: List[Path] = normal_paths + tb_paths
        self.labels: np.ndarray = np.array([0] * len(normal_paths) + [1] * len(tb_paths), dtype=np.int64)

        self.tf = A.Compose(
            [
                A.Resize(self.img_size, self.img_size),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

        if len(self.paths) == 0:
            raise RuntimeError(f"No images found under: {self.root} (expected subfolders: normal/, normal_not/)")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = self.paths[idx]
        y = int(self.labels[idx])

        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise RuntimeError(f"Failed to read image: {p}")

        # handle grayscale (H,W) -> (H,W,3)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.ndim == 3 and img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)

        # BGR -> RGB
        if img.ndim == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        x = self.tf(image=img)["image"]  # torch.Tensor (3,H,W)
        return x, y, p.name

def _safe_loader_kwargs(batch_size: int, num_workers: int, pin_memory: bool, device: torch.device) -> Dict:
    cpu_cnt = os.cpu_count() or 1
    nw = int(max(0, min(num_workers, cpu_cnt)))

    use_pin = bool(pin_memory) and (device.type == "cuda")
    kw: Dict = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": nw,
        "pin_memory": use_pin,
        "drop_last": False,
    }

    # Only valid when num_workers > 0
    if nw > 0:
        kw["prefetch_factor"] = 2
        kw["persistent_workers"] = True

    return kw

def inference_test_across_folds(h: Dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Output folder
    save_root = OUTPUT_DIR / MODEL_NAME / "test_inference"
    save_root.mkdir(parents=True, exist_ok=True)

    # Build test loader once
    ds_test = LateralTestDataset(TEST_DIR, img_size=int(h["img_size"]))
    dl_test = torch.utils.data.DataLoader(
        ds_test,
        **_safe_loader_kwargs(
            batch_size=int(h["batch_size"]),
            num_workers=int(h["num_workers"]),
            pin_memory=bool(h["pin_memory"]),
            device=device,
        ),
    )

    # AMP context (CPU-safe)
    amp_ctx = torch.cuda.amp.autocast(enabled=(device.type == "cuda"), dtype=torch.float16)

    records: List[Dict] = []
    fpr_list: List[np.ndarray] = []
    tpr_list: List[np.ndarray] = []
    auc_list: List[float] = []

    fold_colors = ["red", "blue", "green", "orange", "brown"]
    axis_fontsize = 12

    # Save model summary only once (optional)
    SAVE_MODEL_SUMMARY_ONCE = True
    summary_written = False

    for fold in range(int(h["n_splits"])):
        ckpt_dir = OUTPUT_DIR / f"fold_{fold}" / MODEL_NAME
        if not ckpt_dir.is_dir():
            print(f"⚠️ Skipping fold {fold}: {ckpt_dir} not found")
            continue

        ckpts = sorted(glob.glob(str(ckpt_dir / f"{MODEL_NAME}_fold{fold}_epoch*_*.ckpt")))
        if not ckpts:
            print(f"⚠️ Skipping fold {fold}: no checkpoints")
            continue

        # pick ckpt with lowest val_loss from filename: ..._epochXX_<val_loss>_<val_mcc>.ckpt
        best_loss = float("inf")
        best_ckpt: Optional[str] = None
        pat = re.compile(rf".*_fold{fold}_epoch\d+_(\d+\.\d+)_\d+\.\d+\.ckpt$")
        for p in ckpts:
            m = pat.match(os.path.basename(p))
            if not m:
                continue
            loss = float(m.group(1))
            if loss < best_loss:
                best_loss = loss
                best_ckpt = p

        if best_ckpt is None:
            print(f"⚠️ No valid ckpt for fold {fold}")
            continue

        print(f"\n🎯 Fold {fold}, ckpt={Path(best_ckpt).name}, val_loss={best_loss:.4f}")

        # Load model (expects TBModel available in scope)
        model = TBModel.load_from_checkpoint(best_ckpt, h=h)  # noqa: F821
        model.to(device).eval()

        fold_dir = save_root / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        if SAVE_MODEL_SUMMARY_ONCE and (not summary_written):
            summary_txt = fold_dir / "model_summary.txt"
            print_and_save_model_summary(model, device, int(h["img_size"]), summary_txt)
            summary_written = True

        # Inference
        y_true: List[int] = []
        y_pred: List[int] = []
        y_prob: List[float] = []

        with torch.inference_mode():
            for imgs, labels, _fnames in dl_test:
                imgs = imgs.to(device, non_blocking=True)
                labels_np = labels.detach().cpu().numpy().astype(int).tolist()

                with amp_ctx:
                    logits = model(imgs)

                logits = logits.float()
                probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
                preds = logits.argmax(dim=1).detach().cpu().numpy()

                y_true.extend(labels_np)
                y_pred.extend(preds.astype(int).tolist())
                y_prob.extend(probs.astype(float).tolist())

        y_true_np = np.asarray(y_true, dtype=int)
        y_pred_np = np.asarray(y_pred, dtype=int)
        y_prob_np = np.asarray(y_prob, dtype=float)

        # ---------------------------------------------------------------------
        # Confusion (compute canonical, then transpose to Pred(rows) x True(cols))
        # ---------------------------------------------------------------------
        cm_true_pred = confusion_matrix(y_true_np, y_pred_np, labels=[0, 1])   # [[TN,FP],[FN,TP]]
        cm_pred_true = cm_true_pred.T                                         # [[TN,FN],[FP,TP]]

        TN = int(cm_pred_true[0, 0])
        FN = int(cm_pred_true[0, 1])
        FP = int(cm_pred_true[1, 0])
        TP = int(cm_pred_true[1, 1])

        # Save confusion in reference look
        plot_confusion_pred_true(
            cm_pred_true=cm_pred_true,
            classes=PLOT_LABELS,
            save_path=fold_dir / f"confusion_fold{fold}.png",
            cmap=str(h.get("cmap", "Greens")),
            alpha=float(h.get("alpha", 0.85)),
            xt_label_rotation=int(h.get("xt_label_rotation", 0)),
            xt_label_size=int(h.get("xt_label_size", 22)),
            yt_label_size=int(h.get("yt_label_size", 22)),
            xlabel_font_size=int(h.get("xlabel_font_size", 26)),
            ylabel_font_size=int(h.get("ylabel_font_size", 26)),
            text_color=str(h.get("text_color", "black")),
            text_font_size=int(h.get("text_font_size", 38)),
        )

        # Metrics
        bal_acc = balanced_accuracy_score(y_true_np, y_pred_np)
        sens = recall_score(y_true_np, y_pred_np, pos_label=1)  # TP/(TP+FN)
        spec = TN / (TN + FP) if (TN + FP) else 0.0
        prec = precision_score(y_true_np, y_pred_np, pos_label=1)
        npv = TN / (TN + FN) if (TN + FN) else 0.0
        f1s = f1_score(y_true_np, y_pred_np, pos_label=1)
        mcc = matthews_corrcoef(y_true_np, y_pred_np)
        kappa = cohen_kappa_score(y_true_np, y_pred_np)
        youden = sens + spec - 1

        fpr, tpr, _ = roc_curve(y_true_np, y_prob_np)
        roc_auc = roc_auc_score(y_true_np, y_prob_np)

        records.append(
            {
                "fold": fold,
                "TN": TN,
                "FP": FP,
                "FN": FN,
                "TP": TP,
                "balanced_accuracy": bal_acc,
                "sensitivity": sens,
                "specificity": spec,
                "precision": prec,
                "NPV": npv,
                "F1_score": f1s,
                "MCC": mcc,
                "Cohen_Kappa": kappa,
                "Youden_J": youden,
                "ROC_AUC": roc_auc,
            }
        )

        fpr_list.append(fpr)
        tpr_list.append(tpr)
        auc_list.append(float(roc_auc))

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save metrics CSV
    df = pd.DataFrame(records)
    out_csv = save_root / "test_inference_metrics.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n✅ Saved metrics to {out_csv}")

    # Cross-fold mean±std
    if not df.empty:
        stats = df.drop(columns=["fold"]).agg(["mean", "std"])
        print("\n📊 Cross-Fold Summary Statistics")
        for metric in stats.columns:
            mu, sd = float(stats.loc["mean", metric]), float(stats.loc["std", metric])
            print(f"  • {metric}: {mu:.4f} ± {sd:.4f}")

    # Plot ROC curves (per-fold + mean) with inset zoom
    if fpr_list:
        common_fpr = np.linspace(0.0, 1.0, 200)
        tprs_interp = [np.interp(common_fpr, fpr_i, tpr_i) for fpr_i, tpr_i in zip(fpr_list, tpr_list)]
        mean_tpr = np.mean(tprs_interp, axis=0)
        mean_auc = float(sk_auc(common_fpr, mean_tpr))

        fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
        for i, (fpr_i, tpr_i, auc_i) in enumerate(zip(fpr_list, tpr_list, auc_list)):
            ax_roc.plot(
                fpr_i,
                tpr_i,
                color=fold_colors[i % len(fold_colors)],
                alpha=0.9,
                lw=2,
                label=f"fold-{i}: AUC={auc_i:.4f}",
            )

        ax_roc.plot(
            common_fpr,
            mean_tpr,
            color="black",
            lw=2,
            linestyle="--",
            label=f"Mean ROC (AUC={mean_auc:.4f})",
        )

        ax_roc.set_xlabel("False Positive Rate", fontsize=axis_fontsize)
        ax_roc.set_ylabel("True Positive Rate", fontsize=axis_fontsize)
        ax_roc.legend(loc="best", fontsize=10)
        ax_roc.set_xlim(0.0, 1.0)
        ax_roc.set_ylim(0.0, 1.02)
        ax_roc.grid(False)

        plt.tight_layout()
        roc_fig_path = save_root / "test_roc_curves.png"
        fig_roc.savefig(str(roc_fig_path), dpi=300, bbox_inches="tight")
        print(f"\n✅ Saved ROC curves plot → {roc_fig_path}")
        plt.show()

    print("\n🎉 Test inference and evaluation complete!")

def _basename(x: Any) -> str:
    return Path(str(x)).name

def _is_lateral_lat(fname: str) -> bool:
    """
    Keep lateral filenames robustly.
    Matches stems containing '-LAT' or '_LAT' (case-insensitive), using a LAT view marker.
    """
    s = _basename(fname)
    stem = s.rsplit(".", 1)[0]
    return re.search(r"(?:^|[_-])lat(?:$|[_-])", stem, flags=re.IGNORECASE) is not None or \
           re.search(r"(?:^|[_-])lat$", stem, flags=re.IGNORECASE) is not None or \
           re.search(r"-lat$", stem, flags=re.IGNORECASE) is not None

@torch.no_grad()
def infer_exact(
    h: Dict,
    ckpt_path: Path,
) -> pd.DataFrame:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from contextlib import nullcontext
    if device.type == "cuda":
        # PyTorch >= 2.0 preferred API
        try:
            amp_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        except AttributeError:
            # fallback for older torch
            amp_ctx = torch.cuda.amp.autocast(dtype=torch.bfloat16)
    else:
        amp_ctx = nullcontext()
    # amp_ctx = torch.cuda.amp.autocast(dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()

    dm_test = DataModule(h, fold_idx=None)
    dm_test.setup()
    test_loader = dm_test.test_dataloader()

    model = TBModel.load_from_checkpoint(str(ckpt_path), h=h)
    model.to(device).eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []
    fnames: List[str] = []

    with torch.inference_mode():
        for batch in test_loader:
            if not isinstance(batch, (list, tuple)):
                raise ValueError("Unexpected batch type from DataLoader")

            if len(batch) == 3:
                imgs, labels, _filenames = batch
            elif len(batch) == 2:
                imgs, labels = batch
                _filenames = None
            else:
                raise ValueError(f"Unexpected batch structure with length {len(batch)}")

            imgs = imgs.to(device, non_blocking=(device.type == "cuda"))

            with amp_ctx:
                logits = model(imgs)

            logits = logits.float()
            probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            preds = logits.argmax(dim=1).detach().cpu().numpy()

            if torch.is_tensor(labels):
                labels_np = labels.detach().cpu().numpy().astype(int)
            else:
                labels_np = np.asarray(labels, dtype=int)

            y_true.extend(labels_np.tolist())
            y_pred.extend(preds.tolist())
            y_prob.extend(probs.tolist())

            if _filenames is not None:
                fnames.extend([_basename(x) for x in _filenames])

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    if fnames and (len(fnames) != len(y_true_arr)):
        raise RuntimeError(f"Filename count mismatch: {len(fnames)} vs labels {len(y_true_arr)}")

    out = pd.DataFrame({
        "original": fnames if fnames else [f"idx_{i:05d}" for i in range(len(y_true_arr))],
        "y_true": y_true_arr,
        "model_pred": y_pred_arr,
        "model_prob": y_prob_arr,
    })

    # Optional sanity: ensure these are laterals (won't crash if DataLoader yields different naming)
    if "original" in out.columns:
        kept = out["original"].map(_is_lateral_lat)
        if kept.mean() < 0.95:
            LOG.warning(f"[QC] Only {100.0*kept.mean():.1f}% of inference filenames look like LAT by naming.")

    return out


def main() -> None:
    """Run one explicitly requested operation with the source configuration."""
    global OUTPUT_DIR, TEST_DIR, MODEL_NAME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "validate", "infer", "diagnose-folds"))
    parser.add_argument("--split-root", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--prediction-output")
    args = parser.parse_args()
    if args.action == "infer" and (not args.checkpoint or not args.prediction_output):
        parser.error("infer requires --checkpoint and --prediction-output")
    prediction_output = Path(args.prediction_output) if args.prediction_output else None
    if prediction_output is not None and prediction_output.exists():
        parser.error("Choose a new prediction output path. Existing predictions are preserved.")
    h = dict(CONFIG, output_dir=args.split_root, test_dir=args.test_dir)
    OUTPUT_DIR, TEST_DIR, MODEL_NAME = Path(h["output_dir"]), Path(h["test_dir"]), h["model"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    set_seed(42)
    if args.action == "train":
        histories = train_cv(h)
        plot_all_curves(h, histories)
        plot_combined_curves(h, histories)
    elif args.action == "validate":
        inference_validation_with_curves(h)
    elif args.action == "diagnose-folds":
        inference_test_across_folds(h)
    else:
        predictions = infer_exact(h, Path(args.checkpoint))
        prediction_output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(prediction_output, index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
