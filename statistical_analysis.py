"""CPU-only analysis of frozen predictions with the approved statistical core.

Supply authorized local inputs and a new output directory explicitly. No model
training, inference, checkpoint selection or threshold tuning occurs here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
import hashlib
import importlib.metadata
import json
import logging
import math
import platform
import shutil
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

SR_LOG = logging.getLogger(__name__)

@dataclass(frozen=True)
class StatisticalReanalysisConfig:
    prediction_csv: Path = Path("path/to/predictions.csv")
    demographics_csv: Path = Path("path/to/metadata/file.csv")
    split_root: Path = Path("path/to/physical/split/root")
    checkpoint: Path = Path("path/to/checkpoint.ckpt")
    results_root: Path = Path("path/to/output/directory")
    # Saved outputs from the ORIGINAL comparison script, never a new results run.
    legacy_results_root: Path = Path("path/to/reference/results/directory")
    require_saved_point_estimates: bool = True
    point_estimate_tolerance: float = 1e-12
    primary_multiplicity: str = "holm_all18"
    # Optional CSV: image, PID, source_original. Required for unresolvable augmented files.
    augmentation_lineage_csv: Optional[Path] = None
    # Optional pre-lock development evidence. Must have fold, checkpoint, Youden_J.
    # This audits the existing selection. It NEVER switches the checkpoint.
    validation_selection_csv: Optional[Path] = None
    bootstrap_replicates: int = 5000
    seed: int = 1337
    alpha: float = 0.05
    threshold: float = 0.5
    expected_controls: Optional[int] = 5
    require_complete_readers: bool = True
    run_split_audit: bool = True
    run_coverage_diagnostic: bool = False
    save_bootstrap_replicates: bool = True
    make_plots: bool = True
    create_results_review_package: bool = True
    # False excludes case-level/PID files from the review ZIP. They stay locally.
    include_case_level_files_in_review_package: bool = False
    # Empty by default. Supply independently justified prevalence values if needed.
    target_prevalences: tuple[float, ...] = ()
    # Include a brief source citation for each corresponding prevalence value.
    target_prevalence_sources: tuple[str, ...] = ()

CONFIG = StatisticalReanalysisConfig()
SR_READERS = {"Rad-1": "rad1", "Rad-2": "rad2", "Rad-3": "rad3"}
SR_READER_SOURCE = {
    "rad1": "reader_1_prediction", "rad2": "reader_2_prediction", "rad3": "reader_3_prediction",
}
SR_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SR_COHORT_LABELS = {
    "All": "All TB cases and controls",
    "Confirmed": "Bacteriologically confirmed TB and controls",
    "Unconfirmed": "Clinically diagnosed TB and controls",
}

def sr_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sr_key(value: Any) -> str:
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()


def sr_reader_value(value: Any) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().casefold()
    if text in {"1", "1.0", "cases", "case", "tb", "tuberculosis", "positive", "pos", "true", "yes"}:
        return 1.0
    if text in {"0", "0.0", "controls", "control", "normal", "negative", "neg", "false", "no"}:
        return 0.0
    raise ValueError(f"Unrecognized reader interpretation {value!r}. No silent coercion is allowed.")


def sr_normalize_type(value: Any) -> int:
    text = str(value).strip().casefold()
    if text in {"cases", "case", "tb"}:
        return 1
    if text in {"controls", "control", "normal"}:
        return 0
    raise ValueError(f"Unrecognized reference Type {value!r}")


def sr_prepare_inputs(cfg: StatisticalReanalysisConfig, supplied: Optional[pd.DataFrame], run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not cfg.demographics_csv.is_file():
        raise FileNotFoundError(cfg.demographics_csv)
    meta = pd.read_csv(cfg.demographics_csv, dtype=str, keep_default_na=False)
    if "original" not in meta:
        raise ValueError("Demographics CSV requires the original filename column.")
    required_meta = {"PID", "Type", "MC_status"}
    if not required_meta.issubset(meta):
        raise ValueError(f"Demographics CSV missing {sorted(required_meta - set(meta))}")
    meta["_key"] = meta["original"].map(sr_key)
    # The full metadata table may include other views. LAT is selected by explicit View.
    if "View" in meta:
        lateral = meta["View"].str.strip().str.upper().eq("LAT")
    else:
        lateral = meta["original"].str.contains(r"(?:^|[_-])LAT(?:[_.-]|$)", case=False, regex=True)
    lat = meta.loc[lateral].copy()
    if lat.empty:
        raise ValueError("No LAT records were identified in demographics.")
    duplicates = lat.loc[lat["_key"].duplicated(keep=False)]
    duplicates.to_csv(run / "audit_duplicate_metadata_filenames.csv", index=False)
    if not duplicates.empty:
        raise ValueError("Duplicated LAT filenames in demographics. Resolve them explicitly.")
    if supplied is None:
        if not cfg.prediction_csv.is_file():
            raise FileNotFoundError(
                f"Frozen prediction file not found: {cfg.prediction_csv}. "
                "Enable locked inference in the full script only if saved predictions are unavailable."
            )
        pred = pd.read_csv(cfg.prediction_csv, dtype={"PID": "string", "original": "string"}, float_precision="round_trip")
    else:
        pred = supplied.copy()
    required = {"original", "y_true", "model_pred", "model_prob"}
    if not required.issubset(pred):
        raise ValueError(f"Prediction table missing {sorted(required - set(pred))}")
    pred["_key"] = pred["original"].map(sr_key)
    if pred["_key"].duplicated().any():
        raise ValueError("Frozen predictions contain duplicated filenames.")
    joined = pred.merge(lat, on="_key", how="left", suffixes=("", "_metadata"), validate="one_to_one", indicator=True)
    unmatched = joined.loc[joined["_merge"].ne("both")]
    unmatched.to_csv(run / "audit_unmatched_test_images.csv", index=False)
    if not unmatched.empty:
        raise ValueError("Some test predictions do not match explicit LAT metadata. No image was silently removed.")
    # Prefer authoritative metadata fields, but reject discrepancies in cached fields.
    for field in ("PID", "Type", "MC_status", "View"):
        other = field + "_metadata"
        if other in joined:
            if field in joined:
                a = joined[field].fillna("").astype(str).str.strip().str.casefold()
                b = joined[other].fillna("").astype(str).str.strip().str.casefold()
                if ((a != "") & (a != b)).any():
                    raise ValueError(f"Cached {field} conflicts with current metadata.")
            joined[field] = joined[other]
    joined["PID"] = joined["PID"].astype(str).str.strip()
    if joined["PID"].eq("").any() or joined["PID"].str.casefold().isin({"nan", "none", "unk", "unknown"}).any():
        raise ValueError("Missing or unusable test PID. Independence cannot be assumed.")
    if joined["PID"].duplicated().any():
        joined.loc[joined["PID"].duplicated(keep=False)].to_csv(run / "audit_duplicate_test_pids.csv", index=False)
        raise ValueError("Multiple test images share a PID. Use a patient-cluster analysis, not this independent-patient analysis.")
    for field in ("y_true", "model_pred"):
        vals = pd.to_numeric(joined[field], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(vals).all() or not np.isin(vals, [0, 1]).all():
            raise ValueError(f"{field} must contain binary values.")
        joined[field] = vals.astype(int)
    joined["model_prob"] = pd.to_numeric(joined["model_prob"], errors="raise")
    probs = joined["model_prob"].to_numpy(dtype=float)
    if not np.isfinite(probs).all() or not ((probs >= 0) & (probs <= 1)).all():
        raise ValueError("Invalid continuous TB probabilities.")
    if not np.array_equal(joined["Type"].map(sr_normalize_type).to_numpy(), joined["y_true"].to_numpy()):
        raise ValueError("Folder reference labels conflict with metadata Type.")
    status = joined["MC_status"].fillna("").astype(str).str.strip().str.casefold()
    case_mask = joined["y_true"].eq(1)
    if not status[case_mask].isin({"confirmed", "unconfirmed"}).all():
        raise ValueError("Every TB case must have the source MC_status Confirmed or Unconfirmed.")
    for col, source in SR_READER_SOURCE.items():
        metadata_col = source + "_metadata" if source + "_metadata" in joined else source
        if metadata_col in joined:
            mapped = joined[metadata_col].map(sr_reader_value)
            if col in joined:
                cached = joined[col].map(sr_reader_value)
                equal = (cached == mapped) | (cached.isna() & mapped.isna())
                if not equal.all():
                    raise ValueError(f"Cached {col} differs from current source reader calls.")
            joined[col] = mapped
        elif col in joined:
            joined[col] = joined[col].map(sr_reader_value)
        else:
            raise ValueError(f"Missing reader column {col} and source {source}")
    missing = joined[list(SR_READERS.values())].isna()
    missing_summary = pd.DataFrame({"reader": list(SR_READERS), "missing": missing.sum().to_numpy()})
    missing_summary.to_csv(run / "audit_reader_missingness.csv", index=False)
    if cfg.require_complete_readers and missing.any().any():
        raise ValueError("Incomplete reader calls. Default common-cohort comparisons require all three readers.")
    n_controls = int(joined["y_true"].eq(0).sum())
    if cfg.expected_controls is not None and n_controls != cfg.expected_controls:
        raise ValueError(f"Expected {cfg.expected_controls} controls, found {n_controls}. Check the cohort before proceeding.")
    if joined["y_true"].nunique() != 2:
        raise ValueError("The internal evaluation must contain both classes.")
    threshold_pred = (probs > cfg.threshold).astype(int)
    mismatch = threshold_pred != joined["model_pred"].to_numpy()
    joined.loc[mismatch].to_csv(run / "audit_probability_threshold_disagreements.csv", index=False)
    if mismatch.any():
        raise ValueError(
            "Saved binary predictions disagree with probability > 0.5, possibly from rounded probabilities. "
            "Recover full-precision scores or logits. Do not silently change frozen predictions."
        )
    joined = joined.sort_values("_key").reset_index(drop=True)
    pd.DataFrame([{"stage": "loaded_frozen_predictions", "N": len(pred)},
                  {"stage": "metadata_join_no_drops", "N": len(joined)}]).to_csv(run / "audit_cohort_membership_counts.csv", index=False)
    joined.to_csv(run / "frozen_predictions_with_verified_pids.csv", index=False)
    return joined, lat


def sr_split_audit(cfg: StatisticalReanalysisConfig, meta: pd.DataFrame, test: pd.DataFrame, run: Path) -> dict[str, Any]:
    issues: list[dict[str, str]] = []
    rows: list[dict[str, Any]] = []
    mapping = dict(zip(meta["_key"], meta["PID"].astype(str).str.strip()))
    labels = dict(zip(meta["_key"], meta["Type"].map(sr_normalize_type)))
    if cfg.augmentation_lineage_csv is not None:
        lineage = pd.read_csv(cfg.augmentation_lineage_csv, dtype=str, keep_default_na=False)
        if not {"image", "PID", "source_original"}.issubset(lineage):
            raise ValueError("Lineage CSV requires image, PID, source_original.")
        lineage["_key"] = lineage["image"].map(sr_key)
        if lineage["_key"].duplicated().any():
            raise ValueError("Duplicated lineage image identifiers.")
        for row in lineage.to_dict("records"):
            parent = sr_key(row["source_original"])
            pid = row["PID"].strip()
            if parent not in mapping or pid != mapping[parent]:
                raise ValueError("Lineage parent must resolve to metadata with the same PID.")
            if row["_key"] in mapping and mapping[row["_key"]] != pid:
                raise ValueError("Lineage and metadata PIDs conflict.")
            mapping[row["_key"]] = pid
            labels[row["_key"]] = labels[parent]
    if not cfg.run_split_audit:
        return {"status": "not_run", "complete": False}
    groups: dict[str, list[Path]] = {"test": [cfg.split_root / "test"]}
    for k in range(5):
        for split in ("train", "val"):
            groups[f"fold_{k}/{split}"] = [cfg.split_root / f"fold_{k}" / split]
    for split, roots in groups.items():
        root = roots[0]
        if not root.is_dir():
            issues.append({"split": split, "issue": "directory_missing", "path": str(root)})
            continue
        images = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SR_IMAGE_EXTS)
        if not images:
            issues.append({"split": split, "issue": "no_images", "path": str(root)})
        for p in images:
            key = sr_key(p.name)
            pid = mapping.get(key, "")
            valid_class = "normal_not" if "normal_not" in p.parts else "normal" if "normal" in p.parts else ""
            if pid and valid_class and labels[key] != int(valid_class == "normal_not"):
                raise ValueError(f"Class-folder/source label conflict: {p}")
            rows.append({"split": split, "image": str(p), "key": key, "PID": pid, "class_folder": valid_class})
            if not pid:
                issues.append({"split": split, "issue": "unresolved_pid_or_augmentation_parent", "path": str(p)})
    table = pd.DataFrame(rows, columns=["split", "image", "key", "PID", "class_folder"])
    table.to_csv(run / "audit_split_image_patient_mapping.csv", index=False)
    summary_rows = []
    for (split, cls), group in table.groupby(["split", "class_folder"], sort=False):
        resolved = group.loc[group["PID"].ne("")]
        summary_rows.append({"split": split, "class_folder": cls, "radiographs": len(group),
                             "resolved_unique_patients": resolved["PID"].nunique(),
                             "unresolved_images": int(group["PID"].eq("").sum()),
                             "repeated_resolved_patient_images": len(resolved) - resolved["PID"].nunique()})
    pd.DataFrame(summary_rows).to_csv(run / "audit_split_counts_by_class.csv", index=False)
    pd.DataFrame(issues, columns=["split", "issue", "path"]).to_csv(run / "audit_split_unresolved.csv", index=False)
    test_pids = set(test["PID"])
    disk_test = table.loc[table["split"].eq("test")]
    if not disk_test.empty and (len(disk_test) != len(test) or set(disk_test["key"]) != set(test["_key"])):
        raise ValueError("Saved predictions do not match the current physical test set exactly.")
    overlap_rows = []
    val_sets: list[set[str]] = []
    development: set[str] = set()
    for k in range(5):
        tr = set(table.loc[table["split"].eq(f"fold_{k}/train"), "PID"]) - {""}
        va = set(table.loc[table["split"].eq(f"fold_{k}/val"), "PID"]) - {""}
        development |= tr | va
        val_sets.append(va)
        for comparison, overlap in (("train_vs_val", tr & va), ("development_vs_test", (tr | va) & test_pids)):
            overlap_rows.extend({"fold": k, "comparison": comparison, "PID": p} for p in sorted(overlap))
    for k in range(5):
        for j in range(k):
            overlap_rows.extend({"fold": k, "comparison": f"validation_vs_fold_{j}", "PID": p} for p in sorted(val_sets[k] & val_sets[j]))
    pd.DataFrame(overlap_rows, columns=["fold", "comparison", "PID"]).to_csv(run / "audit_patient_overlap.csv", index=False)
    if overlap_rows:
        raise ValueError("Patient overlap was found across protected partitions. Intervals cannot repair leakage.")
    # Physical CV should train on all other validation patients in each fold.
    if not issues:
        for k in range(5):
            tr = set(table.loc[table["split"].eq(f"fold_{k}/train"), "PID"]) - {""}
            if tr != development - val_sets[k]:
                issues.append({"split": f"fold_{k}/train", "issue": "cv_patient_membership_inconsistent", "path": ""})
        pd.DataFrame(issues, columns=["split", "issue", "path"]).to_csv(run / "audit_split_unresolved.csv", index=False)
    complete = not issues
    if not complete:
        SR_LOG.warning("Split/augmentation provenance is incomplete. Results remain descriptive until this audit is resolved.")
    return {"status": "complete_no_overlap" if complete else "incomplete", "complete": complete,
            "unresolved_records": len(issues), "development_unique_resolved_pids": len(development),
            "selected_fold_1_training_unique_resolved_pids": len(set(table.loc[table["split"].eq("fold_1/train"), "PID"]) - {""}),
            "selected_fold_1_validation_unique_resolved_pids": len(set(table.loc[table["split"].eq("fold_1/val"), "PID"]) - {""})}


# %% Statistical primitives
def sr_counts(y: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    return (int(((y == 0) & (pred == 0)).sum()), int(((y == 0) & (pred == 1)).sum()),
            int(((y == 1) & (pred == 0)).sum()), int(((y == 1) & (pred == 1)).sum()))


def sr_div(x: float, n: float) -> float:
    return float(x / n) if n > 0 else float("nan")


def sr_ci(x: int, n: int, alpha: float, method: str = "beta") -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    lo, hi = proportion_confint(x, n, alpha=alpha, method=method)
    return float(lo), float(hi)


def sr_point_metrics(y: np.ndarray, pred: np.ndarray, score: Optional[np.ndarray]) -> dict[str, float]:
    tn, fp, fn, tp = sr_counts(y, pred)
    se, sp = sr_div(tp, tp + fn), sr_div(tn, tn + fp)
    fpos = sr_div(2 * tp, 2 * tp + fp + fn)
    fneg = sr_div(2 * tn, 2 * tn + fp + fn)
    mcc_denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"accuracy": sr_div(tp + tn, len(y)), "sensitivity": se, "specificity": sp,
            "precision": sr_div(tp, tp + fp), "NPV": sr_div(tn, tn + fn),
            "F1_score": fpos, "F1_macro": (fpos + fneg) / 2,
            "MCC": sr_div(tp * tn - fp * fn, mcc_denom),
            "balanced_accuracy": (se + sp) / 2, "Youden_J": se + sp - 1,
            "ROC_AUC": float(roc_auc_score(y, score)) if score is not None and np.unique(y).size == 2 else float("nan")}


# Superseded 2026-11-06 implementation, preserved as comments.
# SUPERSEDED | def sr_composite_intervals(tn: int, fp: int, fn: int, tp: int, alpha: float) -> dict[str, tuple[float, float]]:
# SUPERSEDED |     """Newcombe independent-proportion score combination and conservative exact bounds.
# SUPERSEDED | 
# SUPERSEDED |     MOVER for J = Se - FPR. This is NOT a paired model-reader difference.
# SUPERSEDED |     CP bounds use two (1-alpha/2) component intervals, with joint >= 1-alpha.
# SUPERSEDED |     AUC bound is derived from Se*Sp <= AUC <= 1-(1-Se)*(1-Sp), at a FIXED threshold.
# SUPERSEDED |     """
# SUPERSEDED |     se, sp = sr_div(tp, tp + fn), sr_div(tn, tn + fp)
# SUPERSEDED |     if not np.isfinite(se + sp):
# SUPERSEDED |         return {name: (float("nan"), float("nan")) for name in ("J_score", "BA_score", "J_exact", "BA_exact", "AUC_bound")}
# SUPERSEDED |     ls, us = sr_ci(tp, tp + fn, alpha)
# SUPERSEDED |     lc, uc = sr_ci(tn, tn + fp, alpha)
# SUPERSEDED |     j = se + sp - 1
# SUPERSEDED |     jl = max(-1.0, j - math.sqrt((se - ls) ** 2 + (sp - lc) ** 2))
# SUPERSEDED |     ju = min(1.0, j + math.sqrt((us - se) ** 2 + (uc - sp) ** 2))
# SUPERSEDED |     els, eus = sr_ci(tp, tp + fn, alpha / 2, "beta")
# SUPERSEDED |     elc, euc = sr_ci(tn, tn + fp, alpha / 2, "beta")
# SUPERSEDED |     return {"J_score": (jl, ju), "BA_score": ((jl + 1) / 2, (ju + 1) / 2),
# SUPERSEDED |             "J_exact": (els + elc - 1, eus + euc - 1),
# SUPERSEDED |             "BA_exact": ((els + elc) / 2, (eus + euc) / 2),
# SUPERSEDED |             "AUC_bound": (els * elc, 1 - (1 - eus) * (1 - euc))}
# SUPERSEDED | 
# SUPERSEDED | 

def sr_composite_intervals(tn: int, fp: int, fn: int, tp: int, alpha: float) -> dict[str, tuple[float, float]]:
    """Conservative transformations of a joint exact binomial component region.

    Each component uses confidence 1-alpha/2. Bonferroni gives the rectangle
    coverage >=1-alpha. This is not an ordinary binomial CI for BA/J/AUC.
    AUC bounds use score>0.5 and independent draws from the two class populations.
    """
    if tp + fn == 0 or tn + fp == 0:
        return {name: (float('nan'), float('nan')) for name in ('J_exact', 'BA_exact', 'AUC_bound')}
    ls, us = sr_ci(tp, tp + fn, alpha / 2, 'beta')
    lc, uc = sr_ci(tn, tn + fp, alpha / 2, 'beta')
    return {'J_exact': (ls + lc - 1, us + uc - 1),
            'BA_exact': ((ls + lc) / 2, (us + uc) / 2),
            'AUC_bound': (ls * lc, 1 - (1 - us) * (1 - uc))}


def sr_cohen(a: np.ndarray, b: np.ndarray) -> float:
    tn, fp, fn, tp = sr_counts(a, b)
    n = tn + fp + fn + tp
    if not n:
        return float("nan")
    observed = (tn + tp) / n
    expected = ((tn + fp) * (tn + fn) + (tp + fn) * (tp + fp)) / n ** 2
    return sr_div(observed - expected, 1 - expected)


def sr_fleiss(ratings: np.ndarray) -> float:
    if ratings.shape[0] == 0:
        return float("nan")
    n, k = ratings.shape
    c1 = ratings.sum(axis=1)
    c0 = k - c1
    agreement = np.mean((c0 * (c0 - 1) + c1 * (c1 - 1)) / (k * (k - 1)))
    p = float(c1.sum() / (n * k))
    expected = p * p + (1 - p) ** 2
    return sr_div(float(agreement) - expected, 1 - expected)


def sr_resample_indices(y: np.ndarray, b: int, rng: np.random.Generator) -> np.ndarray:
    parts = [np.flatnonzero(y == c) for c in (0, 1)]
    # Retains all strata that are present. Composite metrics remain undefined if one is absent.
    return np.concatenate([rng.choice(idx, size=(b, len(idx)), replace=True) for idx in parts if len(idx)], axis=1)


def sr_bootstrap_metrics(y: np.ndarray, pred: np.ndarray, score: Optional[np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    yt, yp = y[idx], pred[idx]
    tp = ((yt == 1) & (yp == 1)).sum(axis=1)
    tn = ((yt == 0) & (yp == 0)).sum(axis=1)
    fp = ((yt == 0) & (yp == 1)).sum(axis=1)
    fn = ((yt == 1) & (yp == 0)).sum(axis=1)
    def divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)
    se, sp = divide(tp, tp + fn), divide(tn, tn + fp)
    result = {"accuracy": (tp + tn) / len(y), "sensitivity": se, "specificity": sp,
              "precision": divide(tp, tp + fp), "NPV": divide(tn, tn + fn),
              "F1_score": divide(2 * tp, 2 * tp + fp + fn),
              "F1_macro": (divide(2 * tp, 2 * tp + fp + fn) + divide(2 * tn, 2 * tn + fp + fn)) / 2,
              "MCC": divide(tp.astype(float) * tn - fp.astype(float) * fn,
                            np.sqrt((tp + fp).astype(float) * (tp + fn) * (tn + fp) * (tn + fn))),
              "balanced_accuracy": (se + sp) / 2, "Youden_J": se + sp - 1}
    if score is not None and len(np.unique(y)) == 2:
        result["ROC_AUC"] = np.array([roc_auc_score(y[s], score[s]) for s in idx], dtype=float)
    return result


def sr_boot_summary(values: np.ndarray, alpha: float) -> dict[str, Any]:
    a = np.asarray(values, dtype=float)
    finite = a[np.isfinite(a)]
    if not len(finite):
        return {"ci_low": np.nan, "ci_high": np.nan, "valid_replicates": 0, "invalid_replicates": len(a),
                "bootstrap_unique_values": 0, "bootstrap_sd": np.nan, "degenerate": False, "informative": False}
    low, high = np.quantile(finite, [alpha / 2, 1 - alpha / 2], method="linear")
    unique = len(np.unique(finite))
    return {"ci_low": float(low), "ci_high": float(high), "valid_replicates": len(finite),
            "invalid_replicates": int(len(a) - len(finite)), "bootstrap_unique_values": unique,
            "bootstrap_sd": float(np.std(finite, ddof=1)) if len(finite) > 1 else np.nan,
            "degenerate": bool(low == high), "informative": bool(low < high),
            "all_replicates_identical": unique == 1}


# Superseded 2026-11-06 implementation, preserved as comments.
# SUPERSEDED | def sr_metric_rows(y: np.ndarray, pred: np.ndarray, score: Optional[np.ndarray], boot: dict[str, np.ndarray], cfg: StatisticalReanalysisConfig) -> list[dict[str, Any]]:
# SUPERSEDED |     tn, fp, fn, tp = sr_counts(y, pred)
# SUPERSEDED |     points = sr_point_metrics(y, pred, score)
# SUPERSEDED |     denom = {"accuracy": (tp + tn, len(y)), "sensitivity": (tp, tp + fn), "specificity": (tn, tn + fp),
# SUPERSEDED |              "precision": (tp, tp + fp), "NPV": (tn, tn + fn)}
# SUPERSEDED |     rows: list[dict[str, Any]] = []
# SUPERSEDED |     for metric, (x, n) in denom.items():
# SUPERSEDED |         for method, role in (("wilson", "main"), ("beta", "sensitivity_analysis")):
# SUPERSEDED |             lo, hi = sr_ci(x, n, cfg.alpha, method)
# SUPERSEDED |             rows.append({"metric": metric, "point": points[metric], "ci_low": lo, "ci_high": hi,
# SUPERSEDED |                          "method": "Wilson_score" if method == "wilson" else "Clopper_Pearson_exact",
# SUPERSEDED |                          "role": role, "numerator": x, "denominator": n,
# SUPERSEDED |                          "status": "defined" if n else "undefined_zero_denominator",
# SUPERSEDED |                          "coverage_note": "binomial_working_model_for_sampled_case_mix" if metric in {"precision", "NPV", "accuracy"} else "independent_patient_binomial"})
# SUPERSEDED |     comp = sr_composite_intervals(tn, fp, fn, tp, cfg.alpha)
# SUPERSEDED |     # Design-aware alternatives condition on the selected case fraction. They do
# SUPERSEDED |     # not transport predictive values to a clinical prevalence.
# SUPERSEDED |     if (tp + fn) > 0 and (tn + fp) > 0:
# SUPERSEDED |         pi = (tp + fn) / len(y)
# SUPERSEDED |         ls, us = sr_ci(tp, tp + fn, cfg.alpha / 2, "beta")
# SUPERSEDED |         lc, uc = sr_ci(tn, tn + fp, cfg.alpha / 2, "beta")
# SUPERSEDED |         def ratio_bound(a: float, b: float, fallback: float) -> float:
# SUPERSEDED |             return a / (a + b) if a + b > 0 else fallback
# SUPERSEDED |         derived = {
# SUPERSEDED |             "accuracy": (pi * ls + (1 - pi) * lc, pi * us + (1 - pi) * uc),
# SUPERSEDED |             "precision": (ratio_bound(pi * ls, (1 - pi) * (1 - lc), 0.0),
# SUPERSEDED |                           ratio_bound(pi * us, (1 - pi) * (1 - uc), 1.0)),
# SUPERSEDED |             "NPV": (ratio_bound((1 - pi) * lc, pi * (1 - ls), 0.0),
# SUPERSEDED |                     ratio_bound((1 - pi) * uc, pi * (1 - us), 1.0)),
# SUPERSEDED |         }
# SUPERSEDED |         for metric, (low, high) in derived.items():
# SUPERSEDED |             rows.append({"metric": metric, "point": points[metric], "ci_low": low, "ci_high": high,
# SUPERSEDED |                          "method": "fixed_case_mix_Bonferroni_CP_components", "role": "design_aware_sensitivity_analysis",
# SUPERSEDED |                          "status": "conditional_on_observed_case_fraction", "prevalence": pi})
# SUPERSEDED |         def f1_at(a: float, b: float, positive: bool = True) -> float:
# SUPERSEDED |             if positive:
# SUPERSEDED |                 return sr_div(2 * pi * a, pi * (1 + a) + (1 - pi) * (1 - b))
# SUPERSEDED |             return sr_div(2 * (1 - pi) * b, (1 - pi) * (1 + b) + pi * (1 - a))
# SUPERSEDED |         def mcc_at(a: float, b: float) -> float:
# SUPERSEDED |             q = pi * a + (1 - pi) * (1 - b)
# SUPERSEDED |             return (a + b - 1) * math.sqrt(pi * (1 - pi) / (q * (1 - q))) if 0 < q < 1 else 0.0
# SUPERSEDED |         # At fixed prevalence, binary F1, macro F1, and MCC are nondecreasing
# SUPERSEDED |         # in both Se and Sp. Apply their monotone transformations to the joint
# SUPERSEDED |         # exact component rectangle. The MCC zero at a constant-prediction
# SUPERSEDED |         # boundary is a continuous limiting value, not a defined point estimate.
# SUPERSEDED |         for metric, bounds in {
# SUPERSEDED |             "F1_score": (f1_at(ls, lc), f1_at(us, uc)),
# SUPERSEDED |             "F1_macro": ((f1_at(ls, lc) + f1_at(ls, lc, False)) / 2,
# SUPERSEDED |                          (f1_at(us, uc) + f1_at(us, uc, False)) / 2),
# SUPERSEDED |             "MCC": (max(-1.0, mcc_at(ls, lc)), min(1.0, mcc_at(us, uc))),
# SUPERSEDED |         }.items():
# SUPERSEDED |             rows.append({"metric": metric, "point": points[metric], "ci_low": bounds[0], "ci_high": bounds[1],
# SUPERSEDED |                          "method": "fixed_case_mix_Bonferroni_CP_monotone_transform",
# SUPERSEDED |                          "role": "supplementary_not_for_manuscript", "status": "conditional_on_observed_case_fraction",
# SUPERSEDED |                          "prevalence": pi, "averaging": "macro" if metric == "F1_macro" else "binary_TB_positive" if metric == "F1_score" else "not_applicable"})
# SUPERSEDED |     for metric, key in (("balanced_accuracy", "BA"), ("Youden_J", "J")):
# SUPERSEDED |         for suffix, role in (("score", "main"), ("exact", "sensitivity_analysis")):
# SUPERSEDED |             lo, hi = comp[key + "_" + suffix]
# SUPERSEDED |             rows.append({"metric": metric, "point": points[metric], "ci_low": lo, "ci_high": hi,
# SUPERSEDED |                          "method": "Newcombe_Wilson_MOVER" if suffix == "score" else "Bonferroni_CP_components",
# SUPERSEDED |                          "role": role, "status": "defined" if np.isfinite(lo + hi) else "undefined_missing_class"})
# SUPERSEDED |     if score is not None:
# SUPERSEDED |         # Use the SAME continuous-score threshold for this bound, not any alternative binary rule.
# SUPERSEDED |         stn, sfp, sfn, stp = sr_counts(y, (score > cfg.threshold).astype(int))
# SUPERSEDED |         lo, hi = sr_composite_intervals(stn, sfp, sfn, stp, cfg.alpha)["AUC_bound"]
# SUPERSEDED |         rows.append({"metric": "ROC_AUC", "point": points["ROC_AUC"], "ci_low": lo, "ci_high": hi,
# SUPERSEDED |                      "method": "conservative_fixed_threshold_CP_component_bound", "role": "supplementary_bound",
# SUPERSEDED |                      "status": "conservative_not_rank_specific", "bound_threshold": cfg.threshold,
# SUPERSEDED |                      "coverage_note": "derived_bound_not_a_standard_AUC_score_interval"})
# SUPERSEDED |         auc_diagnostic = sr_boot_summary(boot["ROC_AUC"], cfg.alpha)
# SUPERSEDED |         rows.append({"metric": "ROC_AUC", "point": points["ROC_AUC"],
# SUPERSEDED |                      "ci_low": np.nan if auc_diagnostic["degenerate"] else auc_diagnostic["ci_low"],
# SUPERSEDED |                      "ci_high": np.nan if auc_diagnostic["degenerate"] else auc_diagnostic["ci_high"],
# SUPERSEDED |                      "method": "percentile_if_informative_otherwise_point_only", "role": "main",
# SUPERSEDED |                      "status": "boundary_CI_not_informative_see_supplementary_bound" if auc_diagnostic["degenerate"] else "nominal_percentile"})
# SUPERSEDED |     # Retain recomputed bootstrap distributions for transparency, not as main boundary intervals.
# SUPERSEDED |     for metric, values in boot.items():
# SUPERSEDED |         summary = sr_boot_summary(values, cfg.alpha)
# SUPERSEDED |         rows.append({"metric": metric, "point": points[metric], "method": "paired_label_stratified_percentile",
# SUPERSEDED |                      "role": "supplementary_not_for_manuscript" if metric in {"F1_score", "F1_macro", "MCC"} else "empirical_bootstrap_diagnostic", **summary,
# SUPERSEDED |                      "status": "degenerate_not_population_certainty" if summary["degenerate"] else "nominal_descriptive"})
# SUPERSEDED |     return rows
# SUPERSEDED | 
# SUPERSEDED | 
# SUPERSEDED | # %% Paired effects and multiplicity

def sr_metric_rows(y: np.ndarray, pred: np.ndarray, score: Optional[np.ndarray], boot: dict[str, np.ndarray], cfg: StatisticalReanalysisConfig) -> list[dict[str, Any]]:
    """Keep empirical estimates. Change interval limits and reporting roles only."""
    tn, fp, fn, tp = sr_counts(y, pred)
    point = sr_point_metrics(y, pred, score)
    rows: list[dict[str, Any]] = []
    for metric, x, n in (('sensitivity', tp, tp + fn), ('specificity', tn, tn + fp)):
        lo, hi = sr_ci(x, n, cfg.alpha, 'beta')
        rows.append({'metric': metric, 'point': point[metric], 'ci_low': lo, 'ci_high': hi,
                     'method': 'Clopper_Pearson_exact_marginal', 'role': 'main',
                     'numerator': x, 'denominator': n, 'status': 'defined' if n else 'undefined_zero_denominator',
                     'coverage_note': 'marginal_95_percent_independent_patient_binomial'})
    comp = sr_composite_intervals(tn, fp, fn, tp, cfg.alpha)
    for metric, key in (('balanced_accuracy', 'BA_exact'), ('Youden_J', 'J_exact')):
        low, high = comp[key]
        rows.append({'metric': metric, 'point': point[metric], 'ci_low': low, 'ci_high': high,
                     'method': 'conservative_Bonferroni_CP_component_bounds', 'role': 'main',
                     'component_confidence_level': 1 - cfg.alpha / 2,
                     'status': 'defined' if np.isfinite(low + high) else 'undefined_missing_class',
                     'coverage_note': 'at_least_95_percent_from_joint_component_rectangle'})
    if score is not None:
        stn, sfp, sfn, stp = sr_counts(y, (score > cfg.threshold).astype(int))
        low, high = sr_composite_intervals(stn, sfp, sfn, stp, cfg.alpha)['AUC_bound']
        rows.append({'metric': 'ROC_AUC', 'point': point['ROC_AUC'], 'ci_low': low, 'ci_high': high,
                     'method': 'conservative_fixed_threshold_CP_component_bound', 'role': 'main',
                     'component_confidence_level': 1 - cfg.alpha / 2, 'bound_threshold': cfg.threshold,
                     'status': 'derived_conservative_bound_not_rank_specific_interval',
                     'coverage_note': 'not_DeLong_not_Obuchowski_Lieber_not_a_standard_rank_specific_AUC_CI'})
    else:
        rows.append({'metric': 'ROC_AUC', 'point': np.nan, 'ci_low': np.nan, 'ci_high': np.nan,
                     'method': 'not_estimable_from_single_binary_reader_call', 'role': 'main',
                     'status': 'not_estimable_binary_reader'})
    if tp + fn > 0 and tn + fp > 0:
        pi = (tp + fn) / len(y)
        ls, us = sr_ci(tp, tp + fn, cfg.alpha / 2, 'beta')
        lc, uc = sr_ci(tn, tn + fp, cfg.alpha / 2, 'beta')
        def ratio_bound(a: float, b: float, fallback: float) -> float:
            return a / (a + b) if a + b > 0 else fallback
        def f1_at(a: float, b: float, positive: bool = True) -> float:
            if positive:
                return sr_div(2 * pi * a, pi * (1 + a) + (1 - pi) * (1 - b))
            return sr_div(2 * (1 - pi) * b, (1 - pi) * (1 + b) + pi * (1 - a))
        def mcc_at(a: float, b: float) -> float:
            q = pi * a + (1 - pi) * (1 - b)
            return (a + b - 1) * math.sqrt(pi * (1 - pi) / (q * (1 - q))) if 0 < q < 1 else 0.0
        bounds = {
            'accuracy': (pi * ls + (1 - pi) * lc, pi * us + (1 - pi) * uc),
            'precision': (ratio_bound(pi * ls, (1 - pi) * (1 - lc), 0.0), ratio_bound(pi * us, (1 - pi) * (1 - uc), 1.0)),
            'NPV': (ratio_bound((1 - pi) * lc, pi * (1 - ls), 0.0), ratio_bound((1 - pi) * uc, pi * (1 - us), 1.0)),
            'F1_score': (f1_at(ls, lc), f1_at(us, uc)),
            'F1_macro': ((f1_at(ls, lc) + f1_at(ls, lc, False)) / 2, (f1_at(us, uc) + f1_at(us, uc, False)) / 2),
            'MCC': (max(-1.0, mcc_at(ls, lc)), min(1.0, mcc_at(us, uc))),
        }
        for metric, (low, high) in bounds.items():
            rows.append({'metric': metric, 'point': point[metric], 'ci_low': low, 'ci_high': high,
                         'method': 'fixed_case_mix_Bonferroni_CP_monotone_transform',
                         'role': 'comparison_support' if metric == 'accuracy' else 'supplementary_not_for_manuscript',
                         'status': 'conditional_on_study_case_fraction' if np.isfinite(point[metric]) else 'undefined_sample_estimate',
                         'study_case_fraction': pi, 'component_confidence_level': 1 - cfg.alpha / 2,
                         'averaging': 'macro' if metric == 'F1_macro' else 'binary_TB_positive' if metric == 'F1_score' else 'not_applicable'})
    for metric, values in boot.items():
        diagnostic = sr_boot_summary(values, cfg.alpha)
        rows.append({'metric': metric, 'point': point[metric], 'method': 'paired_label_stratified_percentile',
                     'role': 'empirical_bootstrap_diagnostic', **diagnostic,
                     'status': 'degenerate_not_population_certainty' if diagnostic['degenerate'] else 'nominal_descriptive'})
    return rows


def sr_exact_p(b: int, c: int) -> float:
    return float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue) if b + c else 1.0


def sr_discordances(y: np.ndarray, model: np.ndarray, reader: np.ndarray) -> tuple[int, int]:
    a, b = model == y, reader == y
    return int((a & ~b).sum()), int((~a & b).sum())


def sr_paired_component_bounds(y: np.ndarray, model: np.ndarray, reader: np.ndarray, alpha: float) -> tuple[float, float]:
    """Conservative interval for a paired difference via two discordance probabilities.

    b/N and c/N are marginal binomial proportions from the paired multinomial.
    Bonferroni coverage does not require those two proportions to be independent.
    """
    if not len(y):
        return float("nan"), float("nan")
    b, c = sr_discordances(y, model, reader)
    lb, ub = sr_ci(b, len(y), alpha / 2, "beta")
    lc, uc = sr_ci(c, len(y), alpha / 2, "beta")
    return max(-1.0, lb - uc), min(1.0, ub - lc)


def sr_paired_rows(y: np.ndarray, model: np.ndarray, reader: np.ndarray, bm: dict[str, np.ndarray], br: dict[str, np.ndarray], cfg: StatisticalReanalysisConfig) -> dict[str, Any]:
    b, c = sr_discordances(y, model, reader)
    pos, neg = y == 1, y == 0
    bp, cp = sr_discordances(y[pos], model[pos], reader[pos])
    bn, cn = sr_discordances(y[neg], model[neg], reader[neg])
    acc_l, acc_u = sr_paired_component_bounds(y, model, reader, cfg.alpha)
    sens_l, sens_u = sr_paired_component_bounds(y[pos], model[pos], reader[pos], cfg.alpha)
    # Two class-specific effect bounds, each at 1-alpha/2, give joint >=1-alpha.
    sl, su = sr_paired_component_bounds(y[pos], model[pos], reader[pos], cfg.alpha / 2)
    cl, cu = sr_paired_component_bounds(y[neg], model[neg], reader[neg], cfg.alpha / 2)
    dj = sr_boot_summary(bm["Youden_J"] - br["Youden_J"], cfg.alpha)
    return {"N": len(y), "N_TB": int(pos.sum()), "N_controls": int(neg.sum()),
            "b_overall": b, "c_overall": c, "delta_accuracy": sr_div(b - c, len(y)),
            "p_accuracy_raw": sr_exact_p(b, c), "delta_accuracy_exact_conservative_low": acc_l,
            "delta_accuracy_exact_conservative_high": acc_u,
            "b_sensitivity": bp, "c_sensitivity": cp,
            "delta_sensitivity": sr_div(bp - cp, int(pos.sum())),
            "p_sensitivity_raw": sr_exact_p(bp, cp) if pos.any() else np.nan,
            "delta_sensitivity_exact_conservative_low": sens_l, "delta_sensitivity_exact_conservative_high": sens_u,
            "b_specificity": bn, "c_specificity": cn,
            "delta_J": sr_div(bp - cp, int(pos.sum())) + sr_div(bn - cn, int(neg.sum())),
            "delta_J_exact_conservative_low": max(-2.0, sl + cl),
            "delta_J_exact_conservative_high": min(2.0, su + cu),
            **{"delta_J_bootstrap_" + k: v for k, v in dj.items()},
            **{"delta_accuracy_bootstrap_" + k: v for k, v in sr_boot_summary(bm["accuracy"] - br["accuracy"], cfg.alpha).items()},
            **{"delta_sensitivity_bootstrap_" + k: v for k, v in sr_boot_summary(bm["sensitivity"] - br["sensitivity"], cfg.alpha).items()}}


def sr_multiplicity(table: pd.DataFrame, cfg: StatisticalReanalysisConfig) -> pd.DataFrame:
    result = table.copy()
    for outcome in ("accuracy", "sensitivity"):
        raw = f"p_{outcome}_raw"
        result[f"p_{outcome}_holm_within_cohort"] = np.nan
        if not np.isfinite(result[raw].to_numpy(dtype=float)).all():
            raise ValueError("A planned paired test is undefined. Do not silently shrink the multiplicity family.")
        for _, indices in result.groupby("cohort", sort=False).groups.items():
            result.loc[indices, f"p_{outcome}_holm_within_cohort"] = multipletests(result.loc[indices, raw], method="holm", alpha=cfg.alpha)[1]
        result[f"p_{outcome}_holm_all9"] = multipletests(result[raw], method="holm", alpha=cfg.alpha)[1]
    # An additional all-18 family makes any across-outcome claim auditable.
    both = np.concatenate([result["p_accuracy_raw"], result["p_sensitivity_raw"]])
    adjusted = multipletests(both, method="holm", alpha=cfg.alpha)[1]
    result["p_accuracy_holm_all18_sensitivity_analysis"] = adjusted[:len(result)]
    result["p_sensitivity_holm_all18_sensitivity_analysis"] = adjusted[len(result):]
    for outcome in ('accuracy', 'sensitivity'):
        result[f'p_{outcome}_holm_all18'] = result[f'p_{outcome}_holm_all18_sensitivity_analysis']
        if cfg.primary_multiplicity == 'holm_all18':
            result[f'p_{outcome}_primary'] = result[f'p_{outcome}_holm_all18']
        else:
            result[f'p_{outcome}_primary'] = result[f'p_{outcome}_holm_all9']
    result['primary_multiplicity_family'] = cfg.primary_multiplicity
    return result


# %% Decision curves, agreement, and reader-defined strata
def sr_nb(y: np.ndarray, pred: np.ndarray, threshold: float, prevalence: float) -> float:
    tn, fp, fn, tp = sr_counts(y, pred)
    return prevalence * sr_div(tp, tp + fn) - (1 - prevalence) * sr_div(fp, tn + fp) * threshold / (1 - threshold)


def sr_dca(y: np.ndarray, prob: np.ndarray, model: np.ndarray, readers: dict[str, np.ndarray], idx: np.ndarray, cfg: StatisticalReanalysisConfig) -> pd.DataFrame:
    grid = np.linspace(0.01, 0.99, 99, dtype=float)
    if len(cfg.target_prevalences) != len(cfg.target_prevalence_sources):
        raise ValueError("Each optional target prevalence requires a corresponding source citation.")
    scenarios = [(float(y.mean()), "sampled_case_mix_only", "observed study composition")]
    for pi, source in zip(cfg.target_prevalences, cfg.target_prevalence_sources):
        if not 0 < pi < 1 or not source.strip():
            raise ValueError("Optional prevalence scenarios require 0<pi<1 and a source.")
        scenarios.append((float(pi), "external_prevalence_scenario_not_clinical_validation", source))
    rows: list[dict[str, Any]] = []
    threshold_sets = {'curve': grid, 'table': np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30], dtype=float)}
    for pi, label, source in scenarios:
        stationary = {"Model_fixed_0.5": model, **readers,
                      "Treat_all": np.ones(len(y), dtype=int), "Treat_none": np.zeros(len(y), dtype=int)}
        cached_boot = {name: sr_bootstrap_metrics(y, pred, None, idx) for name, pred in stationary.items()}
        for grid_kind, values in threshold_sets.items():
            for pt in values:
                candidates = {"Model_threshold_at_pt": (prob >= pt).astype(int), "Model_fixed_0.5": model, **readers,
                              "Treat_all": np.ones(len(y), dtype=int), "Treat_none": np.zeros(len(y), dtype=int)}
                boot_by_strategy = {**cached_boot, "Model_threshold_at_pt": sr_bootstrap_metrics(y, candidates["Model_threshold_at_pt"], None, idx)}
                weight = pt / (1 - pt)
                for name, pred in candidates.items():
                    point = sr_nb(y, pred, pt, pi)
                    boot = boot_by_strategy[name]
                    nbboot = pi * boot["sensitivity"] - (1 - pi) * (1 - boot["specificity"]) * weight
                    if name == "Treat_all":
                        low = high = pi - (1 - pi) * weight
                        interval_note = "deterministic_given_fixed_prevalence"
                    elif name == "Treat_none":
                        low = high = 0.0
                        interval_note = "deterministic_reference"
                    else:
                        tn, fp, fn, tp = sr_counts(y, pred)
                        ls, us = sr_ci(tp, tp + fn, cfg.alpha / 2, "beta")
                        lc, uc = sr_ci(tn, tn + fp, cfg.alpha / 2, "beta")
                        low = pi * ls - (1 - pi) * (1 - lc) * weight
                        high = pi * us - (1 - pi) * (1 - uc) * weight
                        interval_note = "conservative_CP_components_pointwise"
                    summary = sr_boot_summary(nbboot, cfg.alpha)
                    rows.append({"grid_kind": grid_kind, "threshold_probability": pt, "strategy": name, "prevalence": pi, "scenario": label,
                                 "prevalence_source": source, "net_benefit": point,
                                 "conservative_low": low, "conservative_high": high, "interval_note": interval_note,
                                 **{"bootstrap_" + k: v for k, v in summary.items()},
                                 "inference_scope": "exploratory_pointwise_no_threshold_testing"})
                for reader_name, pred in readers.items():
                    for strategy, mp in (("Model_threshold_at_pt", candidates["Model_threshold_at_pt"]), ("Model_fixed_0.5", model)):
                        pos, neg = y == 1, y == 0
                        sl, su = sr_paired_component_bounds(y[pos], mp[pos], pred[pos], cfg.alpha / 2)
                        cl, cu = sr_paired_component_bounds(y[neg], mp[neg], pred[neg], cfg.alpha / 2)
                        mb = boot_by_strategy[strategy]
                        rb = boot_by_strategy[reader_name]
                        delta_boot = pi * (mb["sensitivity"] - rb["sensitivity"]) + (1 - pi) * weight * (mb["specificity"] - rb["specificity"])
                        summary = sr_boot_summary(delta_boot, cfg.alpha)
                        rows.append({"grid_kind": grid_kind, "threshold_probability": pt, "strategy": strategy + " minus " + reader_name,
                                     "prevalence": pi, "scenario": label, "prevalence_source": source,
                                     "net_benefit": sr_nb(y, mp, pt, pi) - sr_nb(y, pred, pt, pi),
                                     "conservative_low": pi * sl + (1 - pi) * weight * cl,
                                     "conservative_high": pi * su + (1 - pi) * weight * cu,
                                     "interval_note": "conservative_paired_discordance_bounds_pointwise",
                                     **{"bootstrap_" + k: v for k, v in summary.items()},
                                     "inference_scope": "exploratory_pointwise_no_threshold_testing"})
    return pd.DataFrame(rows)


def sr_agreement(y: np.ndarray, model: np.ndarray, readers: dict[str, np.ndarray], idx: np.ndarray, cfg: StatisticalReanalysisConfig) -> pd.DataFrame:
    raters = {"Reference": y, "Model": model, **readers}
    rows = []
    names = list(raters)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            point = sr_cohen(raters[a], raters[b])
            boot = np.array([sr_cohen(raters[a][s], raters[b][s]) for s in idx])
            observed = int((raters[a] == raters[b]).sum())
            lo, hi = sr_ci(observed, len(y), cfg.alpha)
            rows.append({"analysis": "Cohen_kappa", "raters": f"{a} vs {b}", "point": point,
                         "N": len(y), **sr_boot_summary(boot, cfg.alpha),
                         "observed_agreement": observed / len(y), "observed_agreement_exact_low": lo,
                         "observed_agreement_exact_high": hi,
                         "note": "Exact binomial bounds concern observed agreement, not kappa"})
    for group in (list(readers), ["Model", *readers]):
        matrix = np.stack([raters[n] for n in group], axis=1)
        boot = np.array([sr_fleiss(matrix[s]) for s in idx])
        rows.append({"analysis": "Fleiss_kappa", "raters": "/".join(group), "point": sr_fleiss(matrix),
                     "N": len(y), **sr_boot_summary(boot, cfg.alpha),
                     "note": "fixed raters, sampled-case-mix descriptive interval"})
    unanimous = np.all(np.stack(list(readers.values()), axis=1) == next(iter(readers.values()))[:, None], axis=1)
    lo, hi = sr_ci(int(unanimous.sum()), len(y), cfg.alpha)
    rows.append({"analysis": "Three_reader_unanimous_agreement", "raters": "/".join(readers),
                 "point": float(unanimous.mean()), "N": len(y), "ci_low": lo, "ci_high": hi,
                 "note": "Exact binomial interval for patient-level unanimity, not Fleiss kappa"})
    return pd.DataFrame(rows)


def sr_difficulty(y: np.ndarray, model: np.ndarray, readers: dict[str, np.ndarray], cfg: StatisticalReanalysisConfig) -> pd.DataFrame:
    wrong = np.stack([r != y for r in readers.values()], axis=1).sum(axis=1)
    masks = {"all_readers_correct": wrong == 0, "at_least_one_reader_incorrect": wrong >= 1,
             "at_least_two_readers_incorrect": wrong >= 2}
    rows = []
    for name, mask in masks.items():
        n = int(mask.sum())
        for method, pred in {"Model": model, **readers}.items():
            x = int((pred[mask] == y[mask]).sum())
            lo, hi = sr_ci(x, n, cfg.alpha)
            rows.append({"stratum": name, "method": method, "N": n, "N_TB": int(y[mask].sum()),
                         "N_controls": int((y[mask] == 0).sum()), "accuracy": sr_div(x, n),
                         "exact_low": lo, "exact_high": hi,
                         "interpretation": "post_hoc_reader_defined_nested_strata_selection_favors_observed_contrast_no_confirmatory_tests"})
        for method, pred in readers.items():
            lo, hi = sr_paired_component_bounds(y[mask], model[mask], pred[mask], cfg.alpha)
            rows.append({"stratum": name, "method": "Model minus " + method, "N": n,
                         "delta_accuracy": sr_div(int((model[mask] == y[mask]).sum()) - int((pred[mask] == y[mask]).sum()), n),
                         "conservative_low": lo, "conservative_high": hi,
                         "interpretation": "descriptive_effect_in_outcome_selected_stratum_not_unbiased_superiority_evidence"})
    return pd.DataFrame(rows)


def sr_coverage_diagnostic(ns: list[int], cfg: StatisticalReanalysisConfig) -> pd.DataFrame:
    """Exact enumeration under hypothetical binomial probabilities, NOT study outcomes."""
    rows = []
    grid = np.linspace(0.0001, 0.9999, 1001)
    for n in sorted(set(n for n in ns if n > 0)):
        x = np.arange(n + 1)
        for method in ("wilson", "beta"):
            lo, hi = proportion_confint(x, n, alpha=cfg.alpha, method=method)
            for p in grid:
                cover = float(np.sum(binom.pmf(x, n, p) * ((lo <= p) & (p <= hi))))
                rows.append({"n": n, "hypothetical_probability": p, "method": method, "coverage": cover,
                             "nominal_coverage": 1 - cfg.alpha, "scope": "method_diagnostic_not_observed_patient_results"})
    return pd.DataFrame(rows)


# %% Point-estimate preservation against the original saved outputs
class PointEstimateAudit:
    """Fail on unexpected point/count changes. No cohort or threshold is repaired here."""
    def __init__(self, cfg: StatisticalReanalysisConfig, run: Path) -> None:
        self.cfg = cfg
        self.run = run
        self.rows: list[dict[str, Any]] = []
        self.sources: dict[str, str] = {}
        self.cache: dict[str, Optional[pd.DataFrame]] = {}
        self.expected_metrics: dict[tuple[str, str, str], float] = {}
        self.expected_pairs: dict[tuple[str, str, str], float] = {}
        self.expected_dca: dict[tuple[str, str, str, str], float] = {}
        self.expected_agreement: dict[tuple[str, str, str], float] = {}
        self.expected_difficulty: dict[tuple[str, str, str, str], float] = {}

    def check(self, category: str, cohort: str, item: str, original: Any, revised: Any, note: str = '') -> None:
        old, new = float(original), float(revised)
        both_nan = bool(np.isnan(old) and np.isnan(new))
        finite = bool(np.isfinite(old) and np.isfinite(new))
        difference = abs(old - new) if finite else np.nan
        passed = both_nan or (finite and difference <= self.cfg.point_estimate_tolerance)
        self.rows.append({'category': category, 'cohort': cohort, 'item': item,
                          'original_point': old, 'revised_point': new, 'absolute_difference': difference,
                          'tolerance': self.cfg.point_estimate_tolerance, 'passed': bool(passed),
                          'status': 'both_undefined' if both_nan else 'unchanged' if passed else 'changed_or_incompatible',
                          'note': note})

    def load(self, relative: str, optional: bool = False) -> Optional[pd.DataFrame]:
        if relative in self.cache:
            return self.cache[relative]
        path = self.cfg.legacy_results_root / relative
        if not path.is_file():
            if not optional:
                self.rows.append({'category': 'missing_saved_reference', 'cohort': relative.split('/')[0],
                                  'item': relative, 'passed': not self.cfg.require_saved_point_estimates,
                                  'status': 'missing_reference_file',
                                  'note': 'No claim of saved-output equivalence can be made for this file.'})
            self.cache[relative] = None
            return None
        self.sources[relative] = sr_sha256(path)
        result = pd.read_csv(path, float_precision='round_trip')
        self.cache[relative] = result
        return result

    def saved_metrics(self, cohort: str, frame: pd.DataFrame) -> None:
        original = self.load(f'{cohort}/metrics/metrics_summary.csv')
        y = frame['y_true'].to_numpy(int)
        for method, col in {'Model': 'model_pred', **SR_READERS}.items():
            pred = frame[col].to_numpy(int)
            score = frame['model_prob'].to_numpy(float) if method == 'Model' else None
            points = sr_point_metrics(y, pred, score)
            for metric, value in points.items():
                self.expected_metrics[(cohort, method, metric)] = value
            if original is None:
                continue
            selected = original.loc[original['method'].eq(method)]
            if len(selected) != 1:
                raise ValueError(f'Expected one saved metric row for {cohort}/{method}.')
            saved = selected.iloc[0]
            counts = sr_counts(y, pred)
            for key, value in zip(('TN', 'FP', 'FN', 'TP'), counts):
                self.check('saved_confusion_counts', cohort, f'{method}/{key}', saved[key], value)
            self.check('saved_sample_size', cohort, method, sum(float(saved[c]) for c in ('TN', 'FP', 'FN', 'TP')), len(y))
            for metric, value in points.items():
                if metric == 'accuracy':
                    previous = (float(saved['TP']) + float(saved['TN'])) / sum(float(saved[c]) for c in ('TN', 'FP', 'FN', 'TP'))
                    self.check('saved_metric', cohort, f'{method}/{metric}', previous, value, 'Derived from saved confusion counts.')
                elif metric in saved.index:
                    self.check('saved_metric', cohort, f'{method}/{metric}', saved[metric], value)
            if 'Cohen_Kappa' in saved.index:
                self.check('saved_metric', cohort, f'{method}/Cohen_Kappa', saved['Cohen_Kappa'], sr_cohen(y, pred))

    def saved_pairs(self, cohort: str, frame: pd.DataFrame) -> None:
        original = self.load(f'{cohort}/stats/paired_stats.csv')
        y, model = frame['y_true'].to_numpy(int), frame['model_pred'].to_numpy(int)
        for method, col in SR_READERS.items():
            reader = frame[col].to_numpy(int)
            b, c = sr_discordances(y, model, reader)
            pos = y == 1
            bp, cp = sr_discordances(y[pos], model[pos], reader[pos])
            pm = sr_point_metrics(y, model, None)
            pr = sr_point_metrics(y, reader, None)
            points = {'N': len(y), 'N_TB': int(pos.sum()), 'N_controls': int((~pos).sum()),
                      'b_overall': b, 'c_overall': c, 'delta_accuracy': (b-c)/len(y),
                      'p_accuracy_raw': sr_exact_p(b, c), 'b_sensitivity': bp, 'c_sensitivity': cp,
                      'delta_sensitivity': (bp-cp)/int(pos.sum()), 'p_sensitivity_raw': sr_exact_p(bp, cp),
                      'delta_J': pm['Youden_J'] - pr['Youden_J']}
            for key, value in points.items():
                self.expected_pairs[(cohort, method, key)] = float(value)
            if original is None:
                continue
            selected = original.loc[original['reader'].eq(method)]
            if len(selected) != 1:
                raise ValueError(f'Expected one saved paired row for {cohort}/{method}.')
            saved = selected.iloc[0]
            aliases = {'b_overall': 'b_overall', 'c_overall': 'c_overall',
                       'p_accuracy_raw': 'mcnemar_p_overall', 'b_sensitivity': 'b_sens_tbpos',
                       'c_sensitivity': 'c_sens_tbpos', 'p_sensitivity_raw': 'mcnemar_p_sens_tbpos',
                       'delta_J': 'delta_YoudenJ'}
            for new, old in aliases.items():
                self.check('saved_paired_comparison', cohort, f'{method}/{new}', saved[old], points[new])
            previous_delta = (float(saved['b_overall']) - float(saved['c_overall'])) / len(y)
            self.check('saved_paired_comparison', cohort, f'{method}/delta_accuracy', previous_delta, points['delta_accuracy'],
                       'Derived from original discordant counts on the verified same cohort.')

    def saved_dca(self, cohort: str, frame: pd.DataFrame) -> None:
        y = frame['y_true'].to_numpy(int)
        score = frame['model_prob'].to_numpy(float)
        model = frame['model_pred'].to_numpy(int)
        readers = {name: frame[col].to_numpy(int) for name, col in SR_READERS.items()}
        pi = float(y.mean())
        sets = {'curve': np.linspace(0.01, 0.99, 99, dtype=float),
                'table': np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30], dtype=float)}
        column_names = {'Model_threshold_at_pt': 'NB_Model', 'Rad-1': 'NB_Rad1', 'Rad-2': 'NB_Rad2',
                        'Rad-3': 'NB_Rad3', 'Treat_all': 'NB_TreatAll', 'Treat_none': 'NB_TreatNone'}
        for kind, thresholds in sets.items():
            filename = 'decision_curve.csv' if kind == 'curve' else 'net_benefit_table.csv'
            saved = self.load(f'{cohort}/dca/{filename}')
            for pt in thresholds:
                candidates = {'Model_threshold_at_pt': (score >= pt).astype(int), 'Model_fixed_0.5': model,
                              **readers, 'Treat_all': np.ones(len(y), int), 'Treat_none': np.zeros(len(y), int)}
                points = {name: sr_nb(y, pred, float(pt), pi) for name, pred in candidates.items()}
                for name in readers:
                    points['Model_threshold_at_pt minus ' + name] = points['Model_threshold_at_pt'] - points[name]
                    points['Model_fixed_0.5 minus ' + name] = points['Model_fixed_0.5'] - points[name]
                for name, value in points.items():
                    self.expected_dca[(cohort, kind, format(float(pt), '.17g'), name)] = value
                if saved is None:
                    continue
                selected = saved.loc[np.isclose(saved['pt'].to_numpy(float), pt, rtol=0, atol=1e-14)]
                if len(selected) != 1:
                    raise ValueError(f'Ambiguous saved DCA threshold {cohort}/{kind}/{pt}.')
                old = selected.iloc[0]
                for name, column in column_names.items():
                    if column in old.index:
                        self.check('saved_dca', cohort, f'{kind}/{pt:.17g}/{name}', old[column], points[name], 'Original DCA >= rule and original threshold grid.')
                if kind == 'table':
                    for i, name in enumerate(readers, 1):
                        column = f'DeltaNB_ModelMinusRad{i}'
                        self.check('saved_dca', cohort, f'{kind}/{pt:.17g}/delta_{name}', old[column], points['Model_threshold_at_pt minus ' + name])

    def saved_agreement(self, cohort: str, frame: pd.DataFrame) -> None:
        saved = self.load(f'{cohort}/agreement_exp1/agreement_metrics_long.csv')
        y, model = frame['y_true'].to_numpy(int), frame['model_pred'].to_numpy(int)
        readers = {name: frame[col].to_numpy(int) for name, col in SR_READERS.items()}
        raters = {'Reference': y, 'Model': model, **readers}
        names = list(raters)
        expected_rows: list[tuple[str, str, str, float]] = []
        for i, a in enumerate(names):
            for b in names[i+1:]:
                label = f'{a} vs {b}'
                old_label = label.replace('Reference', 'Truth')
                expected_rows.append(('Cohen_kappa', label, old_label, sr_cohen(raters[a], raters[b])))
        for group in (list(readers), ['Model', *readers]):
            label = '/'.join(group)
            expected_rows.append(('Fleiss_kappa', label, 'Fleiss ' + chr(954) + ' (' + label + ')',
                                  sr_fleiss(np.stack([raters[n] for n in group], axis=1))))
        for analysis, label, old_label, point in expected_rows:
            self.expected_agreement[(cohort, analysis, label)] = point
            if saved is not None:
                match = saved.loc[saved['pair'].eq(old_label)]
                if len(match) != 1:
                    raise ValueError(f'Expected one saved agreement row: {cohort}/{old_label}.')
                self.check('saved_agreement', cohort, f'{analysis}/{label}', match['kappa'].iloc[0], point)
                self.check('saved_agreement_N', cohort, f'{analysis}/{label}', match['N'].iloc[0], len(y))
        matrix = np.stack(list(readers.values()), axis=1)
        unanimous = np.all(matrix == matrix[:, :1], axis=1)
        self.expected_agreement[(cohort, 'Three_reader_unanimous_agreement', '/'.join(readers))] = float(unanimous.mean())
        summary = self.load(f'{cohort}/fig_agreement/reader_agreement_stats.csv')
        if summary is not None:
            if len(summary) != 1:
                raise ValueError('Expected one saved reader-agreement summary row.')
            old = summary.iloc[0]
            self.check('saved_agreement_N', cohort, 'three_readers', old['N_all3'], len(y))
            for n in range(4):
                key = 'count_3of3_Normal' if n == 0 else 'count_3of3_TB' if n == 3 else f'count_{n}of3_TB'
                self.check('saved_reader_call_counts', cohort, key, old[key], int((matrix.sum(axis=1) == n).sum()))
            old_unanimity = (float(old['count_3of3_Normal']) + float(old['count_3of3_TB'])) / float(old['N_all3'])
            self.check('saved_agreement', cohort, 'unanimity', old_unanimity, float(unanimous.mean()))

    def saved_difficulty(self, cohort: str, frame: pd.DataFrame) -> None:
        saved = self.load(f'{cohort}/difficulty/accuracy_by_difficulty.csv', optional=True)
        y, model = frame['y_true'].to_numpy(int), frame['model_pred'].to_numpy(int)
        readers = {name: frame[col].to_numpy(int) for name, col in SR_READERS.items()}
        recomputed = sr_difficulty(y, model, readers, self.cfg)
        labels = {'all_readers_correct': 'Consensus easy (all readers correct)',
                  'at_least_one_reader_incorrect': 'Consensus hard (' + chr(8805) + '1 reader incorrect)',
                  'at_least_two_readers_incorrect': 'Majority hard (' + chr(8805) + '2 readers incorrect)'}
        for row in recomputed.to_dict('records'):
            method = row['method']
            is_delta = method.startswith('Model minus ')
            field = 'delta_accuracy' if is_delta else 'accuracy'
            self.expected_difficulty[(cohort, row['stratum'], method, field)] = float(row[field])
            if saved is None:
                continue
            match = saved.loc[saved['stratum'].eq(labels[row['stratum']])]
            if len(match) != 1:
                raise ValueError('Saved difficulty stratum could not be matched uniquely.')
            old = match.iloc[0]
            if is_delta:
                key = 'delta_acc_rad' + method[-1]
            else:
                key = 'acc_model' if method == 'Model' else 'acc_rad' + method[-1]
            self.check('saved_difficulty', cohort, row['stratum'] + '/' + method + '/' + field, old[key], row[field])
            self.check('saved_difficulty_N', cohort, row['stratum'] + '/' + method, old['n'], row['N'])

    def verify_difficulty(self, cohort: str, table: pd.DataFrame) -> None:
        for row in table.to_dict('records'):
            field = 'delta_accuracy' if row['method'].startswith('Model minus ') else 'accuracy'
            key = (cohort, row['stratum'], row['method'], field)
            self.check('after_interval_difficulty_point', cohort, '/'.join(key[1:]), self.expected_difficulty[key], row[field])

    def verify_metric_rows(self, cohort: str, table: pd.DataFrame) -> None:
        for row in table.to_dict('records'):
            expected = self.expected_metrics[(cohort, row['method_name'], row['metric'])]
            self.check('after_interval_metric_point', cohort, f"{row['method_name']}/{row['metric']}/{row['role']}", expected, row['point'])

    def verify_pairs(self, cohort: str, row: dict[str, Any]) -> None:
        for (cc, method, key), value in self.expected_pairs.items():
            if cc == cohort and method == row['reader']:
                self.check('after_interval_paired_point', cohort, f'{method}/{key}', value, row[key])

    def verify_dca(self, cohort: str, table: pd.DataFrame) -> None:
        base = table.loc[table['scenario'].eq('sampled_case_mix_only')]
        for row in base.to_dict('records'):
            key = (cohort, row['grid_kind'], format(float(row['threshold_probability']), '.17g'), row['strategy'])
            self.check('after_interval_dca_point', cohort, '/'.join(key[1:]), self.expected_dca[key], row['net_benefit'])

    def verify_agreement(self, cohort: str, table: pd.DataFrame) -> None:
        for row in table.to_dict('records'):
            key = (cohort, row['analysis'], row['raters'])
            self.check('after_interval_agreement_point', cohort, '/'.join(key[1:]), self.expected_agreement[key], row['point'])

    def write(self, stage: str) -> dict[str, Any]:
        report = pd.DataFrame(self.rows)
        report.to_csv(self.run / 'point_estimate_preservation_audit.csv', index=False, float_format='%.17g')
        failed = report.loc[~report['passed'].astype(bool)] if not report.empty else report
        missing = int(report['status'].eq('missing_reference_file').sum()) if not report.empty else 0
        finite = pd.to_numeric(report.get('absolute_difference', pd.Series(dtype=float)), errors='coerce')
        summary = {'stage': stage, 'checks': len(report), 'failed_checks': len(failed), 'missing_reference_files': missing,
                   'all_checks_passed': bool(len(failed) == 0), 'saved_output_equivalence_fully_verified': bool(len(failed) == 0 and missing == 0),
                   'maximum_finite_absolute_difference': float(finite.max()) if finite.notna().any() else None,
                   'tolerance': self.cfg.point_estimate_tolerance, 'reference_file_sha256': self.sources}
        (self.run / 'point_estimate_verification_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        reference_rows = [{'cohort': c, 'method_name': m, 'metric': k, 'point': v}
                          for (c,m,k), v in self.expected_metrics.items()]
        pd.DataFrame(reference_rows).to_csv(self.run / 'point_estimates_reference_recomputed.csv', index=False, float_format='%.17g')
        return summary

    def require_pass(self, stage: str) -> dict[str, Any]:
        summary = self.write(stage)
        if not summary['all_checks_passed']:
            raise ValueError('Point-estimate preservation failed. Read point_estimate_preservation_audit.csv. No changed points will be accepted silently.')
        return summary


def sr_cohort_frames(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cohorts = {'All': frame.copy()}
    status = frame['MC_status'].str.strip().str.casefold()
    for cohort, value in (('Confirmed', 'confirmed'), ('Unconfirmed', 'unconfirmed')):
        cohorts[cohort] = frame.loc[frame['y_true'].eq(0) | status.eq(value)].copy()
    for name, subset in cohorts.items():
        if subset['y_true'].nunique() != 2:
            raise ValueError(f'{name} lacks a reference class. No subgroup is silently omitted.')
    return cohorts


def sr_main_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    main = metrics.loc[metrics['role'].eq('main')]
    for (cohort, method), group in main.groupby(['cohort', 'method_name'], sort=False):
        first = group.iloc[0]
        record: dict[str, Any] = {'cohort': cohort, 'method_name': method,
                                 **{k: first[k] for k in ('N', 'N_TB', 'N_controls', 'TP', 'FP', 'FN', 'TN')}}
        for metric in ('sensitivity', 'specificity', 'balanced_accuracy', 'Youden_J', 'ROC_AUC'):
            selected = group.loc[group['metric'].eq(metric)]
            if len(selected) != 1:
                raise ValueError(f'Expected one main interval for {cohort}/{method}/{metric}.')
            row = selected.iloc[0]
            for key in ('point', 'ci_low', 'ci_high', 'method', 'status'):
                record[metric + '_' + key] = row[key]
        record['confidence_level'] = .95
        record['AUC_interval_note'] = 'Derived conservative fixed-threshold bound. Not a standard rank-specific AUC interval.'
        rows.append(record)
    return pd.DataFrame(rows)


def sr_check_interval_outputs(table: pd.DataFrame, cfg: StatisticalReanalysisConfig) -> None:
    """Runtime checks on primary and preferred supplemental interval outputs."""
    eligible = table.loc[~table['role'].eq('empirical_bootstrap_diagnostic')]
    for row in eligible.to_dict('records'):
        p, lo, hi = float(row['point']), float(row['ci_low']), float(row['ci_high'])
        if np.isfinite(p):
            if not np.isfinite(lo + hi) or lo > p + cfg.point_estimate_tolerance or hi < p - cfg.point_estimate_tolerance:
                raise ValueError(f"Interval does not contain its unchanged estimate: {row['method_name']}/{row['metric']}")
        if np.isfinite(lo + hi):
            lower = -1.0 if row['metric'] in {'Youden_J', 'MCC'} else 0.0
            if lo < lower - cfg.point_estimate_tolerance or hi > 1 + cfg.point_estimate_tolerance or lo > hi:
                raise ValueError('Invalid confidence bounds.')
    exact = table.loc[table['method'].eq('conservative_Bonferroni_CP_component_bounds')]
    for _, group in exact.groupby('method_name'):
        ba = group.loc[group['metric'].eq('balanced_accuracy')].iloc[0]
        jj = group.loc[group['metric'].eq('Youden_J')].iloc[0]
        for key in ('point', 'ci_low', 'ci_high'):
            if abs(float(jj[key]) - (2 * float(ba[key]) - 1)) > cfg.point_estimate_tolerance:
                raise ValueError('BA and J do not satisfy their required affine relationship.')


def sr_method_specification() -> dict[str, Any]:
    return {'revision_date': '2026-11-12', 'specification_timing': 'revision_time_not_claimed_as_original_prespecification',
            'main_metrics': ['sensitivity', 'specificity', 'balanced_accuracy', 'Youden_J', 'ROC_AUC'],
            'sensitivity_specificity': 'marginal two-sided Clopper-Pearson 95% intervals',
            'composite_region': 'two 97.5% Clopper-Pearson components, Bonferroni joint coverage >=95%',
            'balanced_accuracy': '[(Lse+Lsp)/2,(Use+Usp)/2]',
            'youden': '[Lse+Lsp-1,Use+Usp-1]',
            'AUC': '[Lse*Lsp,1-(1-Use)*(1-Usp)] at unchanged score>0.5',
            'AUC_scope': 'derived conservative bound, not DeLong, not Obuchowski-Lieber, not a standard rank-specific CI',
            'supplementary_metrics': ['accuracy', 'precision', 'NPV', 'F1_score', 'F1_macro', 'MCC'],
            'supplementary_intervals': 'monotone transformations of the same joint region at the fixed observed case fraction',
            'DCA_rule': 'model probability >= threshold, original linspace curve grid and original six table thresholds',
            'DCA_uncertainty': 'nominal pointwise paired stratified bootstrap diagnostics and conservative component bounds',
            'agreement_uncertainty': 'paired class-stratified patient bootstrap for fixed readers, degeneracy/undefined flags',
            'agreement_observed_proportions': 'exact binomial intervals, not kappa intervals',
            'tests': 'two-sided exact McNemar for accuracy and TB-positive sensitivity',
            'multiplicity': 'Holm18 primary across retained outcome/cohort/reader tests. Holm3 and separate Holm9 also saved.',
            'scope': 'nominal intervals, no simultaneous guarantee across all readers/cohorts/thresholds',
            'bootstrap_replicates': 5000, 'seed': 1337,
            'references': ['https://pubmed.ncbi.nlm.nih.gov/9595616/',
                           'https://pubmed.ncbi.nlm.nih.gov/16927452/',
                           'https://pubmed.ncbi.nlm.nih.gov/12458878/',
                           'https://www.jstor.org/stable/4615733',
                           'https://pmc.ncbi.nlm.nih.gov/articles/PMC3148204/']}


def sr_create_review_package(run: Path, cfg: StatisticalReanalysisConfig) -> Path:
    """Package numerical outputs for review. Exclude original filenames/PIDs by default."""
    root_allowed = {'run_manifest.json', 'analysis.log', 'analysis_source_used.py', 'interval_method_specification.json',
                    'point_estimate_preservation_audit.csv', 'point_estimate_verification_summary.json',
                    'point_estimates_reference_recomputed.csv', 'all_cohorts_metrics.csv', 'main_performance_table_all_cohorts.csv',
                    'paired_comparisons_holm3_holm9_holm18.csv', 'paired_comparisons_main.csv',
                    'audit_cohort_membership_counts.csv', 'audit_reader_missingness.csv', 'audit_split_counts_by_class.csv',
                    'READ_RESULTS_FIRST.txt', 'RESULTS_REVIEW_README.txt', 'binomial_interval_coverage_method_diagnostic.csv'}
    cohort_allowed = {'metrics_all_interval_methods.csv', 'metrics_main.csv', 'main_performance_table.csv',
                      'auc_boundary_diagnostics_and_conservative_bound.csv', 'paired_comparisons.csv',
                      'agreement_intervals.csv', 'reader_defined_difficulty_descriptive.csv',
                      'decision_curve_pointwise_exploratory.csv', 'decision_curve_selected_thresholds_exploratory.csv'}
    selected = []
    for path in sorted(run.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(run)
        if len(relative.parts) == 1 and path.name in root_allowed:
            selected.append(path)
        elif len(relative.parts) == 1 and path.name == 'verification_predictions_deidentified.csv':
            selected.append(path)
        elif len(relative.parts) == 2 and relative.parts[0] in SR_COHORT_LABELS and (path.name in cohort_allowed or path.suffix == '.png'):
            selected.append(path)
        elif cfg.include_case_level_files_in_review_package and (path.suffix in {'.csv', '.npz'}):
            selected.append(path)
    archive = run / ('results_for_review_' + run.name + '.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as handle:
        for path in selected:
            handle.write(path, arcname=run.name + '/' + path.relative_to(run).as_posix())
    return archive


# %% Figures and execution
def sr_figures(frame: pd.DataFrame, cohort: str, out: Path, dca: pd.DataFrame, cfg: StatisticalReanalysisConfig) -> None:
    import matplotlib.pyplot as plt
    y, score = frame["y_true"].to_numpy(int), frame["model_prob"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7, 6))
    fpr, tpr, _ = roc_curve(y, score)
    ax.plot(fpr, tpr, color="black", label=f"Model AUROC = {roc_auc_score(y, score):.4f}")
    for name, col, color, marker in (("Model", "model_pred", "green", "o"), ("Rad-1", "rad1", "red", "^"),
                                      ("Rad-2", "rad2", "blue", "s"), ("Rad-3", "rad3", "saddlebrown", "D")):
        tn, fp, fn, tp = sr_counts(y, frame[col].to_numpy(int))
        ax.scatter(sr_div(fp, fp + tn), sr_div(tp, tp + fn), color=color, marker=marker, label=name)
        matrix = np.array([[tp, fp], [fn, tn]])
        cf, ca = plt.subplots(figsize=(5, 5))
        ca.imshow(matrix, cmap={"Model": "Greens", "Rad-1": "Reds", "Rad-2": "Blues", "Rad-3": "Greys"}[name], vmin=0, vmax=max(1, int(matrix.max()) * 2))
        ca.set_xticks([0, 1], ["TB", "Normal"])
        ca.set_yticks([0, 1], ["TB", "Normal"])
        ca.set_xlabel("Reference classification")
        ca.set_ylabel("Prediction")
        for (r, c), val in np.ndenumerate(matrix):
            ca.text(c, r, str(val), ha="center", va="center", fontsize=24)
        cf.tight_layout()
        cf.savefig(out / f"confusion_{name}.png", dpi=400)
        plt.close(cf)
    ax.set(xlabel="False positive rate", ylabel="Sensitivity", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "roc_with_reader_operating_points.png", dpi=400)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 6))
    base = dca.loc[dca["scenario"].eq("sampled_case_mix_only") & dca["grid_kind"].eq("curve") & ~dca["strategy"].str.contains(" minus ")]
    for strategy, group in base.groupby("strategy", sort=False):
        ax.plot(group["threshold_probability"], group["net_benefit"], label=strategy)
    ax.set(xlabel="Threshold probability", ylabel="Net benefit within sampled case mix",
           title=f"{SR_COHORT_LABELS[cohort]}: exploratory only")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "decision_curve_sampled_case_mix_exploratory.png", dpi=400)
    plt.close(fig)


def run_statistical_reanalysis(cfg: StatisticalReanalysisConfig = CONFIG, supplied_predictions: Optional[pd.DataFrame] = None) -> Path:
    if cfg.alpha != .05 or cfg.threshold != .5:
        raise ValueError('This approved revision uses 95% bounds and the frozen 0.5 classification boundary.')
    if cfg.bootstrap_replicates < 2:
        raise ValueError('At least two bootstrap replicates are required.')
    if not cfg.require_complete_readers:
        raise ValueError('The point-preserving revision cannot silently change reader-specific missing-data cohorts. Keep require_complete_readers=True.')
    if cfg.primary_multiplicity not in {'holm_all18', 'holm_all9'}:
        raise ValueError('primary_multiplicity must be holm_all18 or holm_all9.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    run = cfg.results_root / stamp
    run.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(run / 'analysis.log', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
    SR_LOG.addHandler(handler)
    manifest: dict[str, Any] = {'configuration': asdict(cfg), 'revision': '2026-11-12', 'status': 'started',
        'created_utc': stamp, 'python': platform.python_version(),
        'checkpoint_selection': 'existing_fold_1_code_index_1_one_based_fold_2_not_reselected',
        'primary_multiplicity': cfg.primary_multiplicity,
        'code_executed_training': False, 'code_executed_threshold_tuning': False,
        'AUC_interval_scope': 'derived_conservative_fixed_threshold_bound_not_standard_rank_specific_interval',
        'point_estimate_preservation': 'pending'}
    audit: Optional[PointEstimateAudit] = None
    for package in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'statsmodels', 'matplotlib'):
        try:
            manifest[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            manifest[package] = 'not_installed'
    try:
        specification = sr_method_specification()
        specification['bootstrap_replicates'] = cfg.bootstrap_replicates
        specification['seed'] = cfg.seed
        specification['actual_primary_multiplicity'] = cfg.primary_multiplicity
        (run / 'interval_method_specification.json').write_text(json.dumps(specification, indent=2), encoding='utf-8')
        (run / 'READ_RESULTS_FIRST.txt').write_text(
            'Main table: sensitivity, specificity, balanced accuracy, Youden J, model AUC.\n'
            'Sensitivity/specificity: marginal exact Clopper-Pearson 95% CIs.\n'
            'BA/J: conservative bounds from simultaneous exact binomial components.\n'
            'AUC: derived conservative fixed-threshold bound, not a standard rank-specific CI.\n'
            'PPV/NPV/F1/MCC remain in supplementary outputs with conservative bounds.\n'
            'Bootstrap distributions are diagnostics. A collapsed interval is not population certainty.\n'
            'Original DCA >= threshold rule and grids are preserved. Kappa point definitions are preserved.\n'
            'Read the manifest, point-preservation report, and split audit before interpretation.\n'
            'Unknown augmentation lineage or undocumented model-selection timing remains unresolved.\n', encoding='utf-8')
        (run / 'RESULTS_REVIEW_README.txt').write_text(
            'Send results_for_review_<timestamp>.zip to the assistant. It includes aggregate results,\n'
            'the executed code, diagnostics, and a verification table without filenames or PIDs.\n'
            'The full frozen-prediction table and PID/augmentation audit details remain locally.\n'
            'No images, checkpoint, or source demographics CSV is required for the first review.\n'
            'If execution fails, send the ZIP anyway with the notebook traceback.\n'
            'Later attach the current Word manuscript and the existing DCA/kappa paragraphs.\n', encoding='utf-8')
        for label, path in (('predictions', cfg.prediction_csv), ('demographics', cfg.demographics_csv), ('checkpoint', cfg.checkpoint)):
            manifest[label + '_sha256'] = sr_sha256(path) if path.is_file() else 'not_available'
        if '__file__' in globals() and Path(__file__).is_file():
            manifest['code_sha256'] = sr_sha256(Path(__file__))
            shutil.copy2(Path(__file__), run / 'analysis_source_used.py')
        if cfg.augmentation_lineage_csv is not None:
            manifest['augmentation_lineage_sha256'] = sr_sha256(cfg.augmentation_lineage_csv)
        frame, metadata = sr_prepare_inputs(cfg, supplied_predictions, run)
        manifest['prediction_origin'] = 'supplied_locked_inference_predictions' if supplied_predictions is not None else 'saved_frozen_predictions'
        manifest['verified_prediction_table_sha256'] = sr_sha256(run / 'frozen_predictions_with_verified_pids.csv')
        verification = frame[['y_true', 'model_pred', 'model_prob', *SR_READERS.values()]].copy()
        verification.insert(0, 'row_id', np.arange(1, len(frame) + 1))
        verification['diagnostic_subgroup'] = np.where(frame['y_true'].eq(0), 'Control', frame['MC_status'])
        verification.to_csv(run / 'verification_predictions_deidentified.csv', index=False, float_format='%.17g')
        manifest['split_patient_audit'] = sr_split_audit(cfg, metadata, frame, run)
        manifest['selection_evidence_verified'] = False
        if cfg.validation_selection_csv is not None:
            selection = pd.read_csv(cfg.validation_selection_csv, float_precision='round_trip')
            if not {'fold', 'checkpoint', 'Youden_J'}.issubset(selection) or len(selection) != 5 or selection['fold'].nunique() != 5:
                raise ValueError('Selection evidence requires fold, checkpoint, Youden_J for exactly five retained fold checkpoints.')
            selected = selection.loc[selection['checkpoint'].map(sr_key).eq(sr_key(cfg.checkpoint))]
            selection.to_csv(run / 'provided_validation_selection_evidence.csv', index=False)
            if len(selected) != 1 or not np.isfinite(selection['Youden_J']).all():
                raise ValueError('The already selected checkpoint must occur once in valid historical validation evidence.')
            if float(selected['Youden_J'].iloc[0]) != float(selection['Youden_J'].max()):
                raise ValueError('The fixed checkpoint does not maximize the provided validation J. No model is reselected from test outcomes.')
            manifest['selection_evidence_verified'] = True
            manifest['selection_evidence_limit'] = 'J_table_consistency_only_minimum_loss_and_prelock_timing_require_original_records'
            manifest['selection_evidence_sha256'] = sr_sha256(cfg.validation_selection_csv)
        cohorts = sr_cohort_frames(frame)
        audit = PointEstimateAudit(cfg, run)
        for cohort, current in cohorts.items():
            SR_LOG.info('Checking unchanged original points: %s', cohort)
            audit.saved_metrics(cohort, current)
            audit.saved_pairs(cohort, current)
            audit.saved_dca(cohort, current)
            audit.saved_agreement(cohort, current)
            audit.saved_difficulty(cohort, current)
        manifest['point_estimate_preservation'] = audit.require_pass('preflight_against_saved_original_outputs')
        all_metrics: list[pd.DataFrame] = []
        all_main: list[pd.DataFrame] = []
        comparisons: list[dict[str, Any]] = []
        ns: list[int] = []
        for cohort_index, (cohort, current) in enumerate(cohorts.items()):
            cdir = run / cohort
            cdir.mkdir()
            current.to_csv(cdir / 'analysis_cohort.csv', index=False)
            y, model = current['y_true'].to_numpy(int), current['model_pred'].to_numpy(int)
            scores = current['model_prob'].to_numpy(float)
            readers = {name: current[col].to_numpy(int) for name, col in SR_READERS.items()}
            rng = np.random.default_rng(np.random.SeedSequence([cfg.seed, cohort_index]))
            indices = sr_resample_indices(y, cfg.bootstrap_replicates, rng)
            ns.extend([len(y), int((y == 1).sum()), int((y == 0).sum())])
            distributions: dict[str, np.ndarray] = {'sampled_indices': indices}
            rows: list[dict[str, Any]] = []
            boot_by_method: dict[str, dict[str, np.ndarray]] = {}
            for method, pred in {'Model': model, **readers}.items():
                boot = sr_bootstrap_metrics(y, pred, scores if method == 'Model' else None, indices)
                boot_by_method[method] = boot
                local = sr_metric_rows(y, pred, scores if method == 'Model' else None, boot, cfg)
                tn, fp, fn, tp = sr_counts(y, pred)
                for record in local:
                    record.update({'cohort': cohort, 'method_name': method, 'N': len(y), 'N_TB': int(y.sum()),
                                   'N_controls': int((y == 0).sum()), 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp,
                                   'confidence_level': 1 - cfg.alpha})
                rows.extend(local)
                distributions.update({method.replace('-', '_') + '__' + key: value for key, value in boot.items()})
            metrics = pd.DataFrame(rows)
            sr_check_interval_outputs(metrics, cfg)
            audit.verify_metric_rows(cohort, metrics)
            metrics.to_csv(cdir / 'metrics_all_interval_methods.csv', index=False, float_format='%.17g')
            metrics.loc[metrics['role'].eq('main')].to_csv(cdir / 'metrics_main.csv', index=False, float_format='%.17g')
            metrics.loc[metrics['metric'].eq('ROC_AUC')].to_csv(cdir / 'auc_boundary_diagnostics_and_conservative_bound.csv', index=False, float_format='%.17g')
            main = sr_main_table(metrics)
            main.to_csv(cdir / 'main_performance_table.csv', index=False, float_format='%.17g')
            all_metrics.append(metrics)
            all_main.append(main)
            if cfg.save_bootstrap_replicates:
                np.savez_compressed(cdir / 'paired_stratified_bootstrap_distributions.npz', **distributions)
            for method, reader in readers.items():
                pair = sr_paired_rows(y, model, reader, boot_by_method['Model'], boot_by_method[method], cfg)
                pair.update({'cohort': cohort, 'reader': method})
                audit.verify_pairs(cohort, pair)
                comparisons.append(pair)
            agreement = sr_agreement(y, model, readers, indices, cfg)
            audit.verify_agreement(cohort, agreement)
            agreement.to_csv(cdir / 'agreement_intervals.csv', index=False, float_format='%.17g')
            difficulty = sr_difficulty(y, model, readers, cfg)
            audit.verify_difficulty(cohort, difficulty)
            difficulty.to_csv(cdir / 'reader_defined_difficulty_descriptive.csv', index=False, float_format='%.17g')
            dca = sr_dca(y, scores, model, readers, indices, cfg)
            audit.verify_dca(cohort, dca)
            dca.to_csv(cdir / 'decision_curve_pointwise_exploratory.csv', index=False, float_format='%.17g')
            dca.loc[dca['grid_kind'].eq('table')].to_csv(cdir / 'decision_curve_selected_thresholds_exploratory.csv', index=False, float_format='%.17g')
            audit.require_pass('after_interval_calculation_' + cohort)
            patterns = current[['PID', 'original', 'y_true', 'model_pred', *SR_READERS.values()]].copy()
            patterns['reader_pattern'] = current[list(SR_READERS.values())].astype(int).astype(str).agg(''.join, axis=1)
            patterns['model_correct'] = model == y
            patterns.to_csv(cdir / 'joint_predictions_and_errors.csv', index=False)
            if cfg.make_plots:
                sr_figures(current, cohort, cdir, dca, cfg)
            SR_LOG.info('Completed %s: %d TB radiographs, %d controls', cohort, int(y.sum()), int((y == 0).sum()))
        pd.concat(all_metrics, ignore_index=True).to_csv(run / 'all_cohorts_metrics.csv', index=False, float_format='%.17g')
        pd.concat(all_main, ignore_index=True).to_csv(run / 'main_performance_table_all_cohorts.csv', index=False, float_format='%.17g')
        paired = sr_multiplicity(pd.DataFrame(comparisons), cfg)
        if len(paired) != 9:
            raise ValueError('The full comparison plan requires nine cohort-reader pairs.')
        paired.to_csv(run / 'paired_comparisons_holm3_holm9_holm18.csv', index=False, float_format='%.17g')
        primary_columns = ['cohort', 'reader', 'N', 'N_TB', 'N_controls', 'b_overall', 'c_overall', 'delta_accuracy',
                           'delta_accuracy_exact_conservative_low', 'delta_accuracy_exact_conservative_high',
                           'p_accuracy_raw', 'p_accuracy_primary', 'b_sensitivity', 'c_sensitivity', 'delta_sensitivity',
                           'delta_sensitivity_exact_conservative_low', 'delta_sensitivity_exact_conservative_high',
                           'p_sensitivity_raw', 'p_sensitivity_primary', 'delta_J', 'delta_J_exact_conservative_low',
                           'delta_J_exact_conservative_high', 'primary_multiplicity_family']
        paired[primary_columns].to_csv(run / 'paired_comparisons_main.csv', index=False, float_format='%.17g')
        for cohort in cohorts:
            paired.loc[paired['cohort'].eq(cohort)].to_csv(run / cohort / 'paired_comparisons.csv', index=False, float_format='%.17g')
        if cfg.run_coverage_diagnostic:
            sr_coverage_diagnostic(ns, cfg).to_csv(run / 'binomial_interval_coverage_method_diagnostic.csv', index=False)
        manifest['point_estimate_preservation'] = audit.require_pass('completed_all_point_preservation_checks')
        for label, path in (('predictions', cfg.prediction_csv), ('demographics', cfg.demographics_csv)):
            if path.is_file() and manifest[label + '_sha256'] != sr_sha256(path):
                raise ValueError('An input file changed during the analysis. No results are accepted as a frozen reanalysis.')
        manifest['input_files_unchanged'] = True
        manifest['N_internal_test'] = len(frame)
        manifest['N_internal_controls'] = int(frame['y_true'].eq(0).sum())
        manifest['all_model_predictions_correct'] = bool(frame['y_true'].eq(frame['model_pred']).all())
        manifest['empirical_model_AUC'] = float(roc_auc_score(frame['y_true'], frame['model_prob']))
        manifest['manuscript_interpretation_requires_review'] = True
        manifest['scope_limitations'] = [
            'CI changes cannot repair source confounding, incorporation bias, missing competing diagnoses, or patient leakage.',
            'AUC limits are a derived conservative fixed-threshold construction, not a standard rank-specific interval.',
            'Predictive values, F1, MCC, accuracy and DCA are conditional on the sampled case fraction.',
            'Kappa/bootstrap and DCA intervals are descriptive. DCA limits are pointwise, not simultaneous bands.',
            'Effect confidence bounds are not inversions of the McNemar tests or Holm-adjusted simultaneous intervals.',
            'A validation J table cannot establish historical pre-lock timing or minimum-loss checkpoint selection.',
            'An incomplete augmentation ancestry audit prevents an unqualified patient-disjoint validation claim.',
        ]
        manifest['status'] = 'completed'
        SR_LOG.info('Completed point-preserving reanalysis. Results: %s', run)
        return run
    except Exception as exc:
        manifest['status'] = 'failed'
        manifest['error'] = repr(exc)
        if audit is not None:
            manifest['point_estimate_preservation'] = audit.write('stopped_with_diagnostics')
        SR_LOG.exception('Analysis stopped. Preserve the results directory and review the diagnostics: %s', run)
        raise
    finally:
        if cfg.create_results_review_package:
            manifest['review_package'] = 'results_for_review_' + run.name + '.zip'
        (run / 'run_manifest.json').write_text(json.dumps(manifest, indent=2, default=str, allow_nan=False), encoding='utf-8')
        SR_LOG.removeHandler(handler)
        handler.close()
        if cfg.create_results_review_package:
            try:
                package = sr_create_review_package(run, cfg)
                print('Results package to return for review:', package)
            except Exception as exc:
                manifest['review_package_error'] = repr(exc)
                (run / 'run_manifest.json').write_text(json.dumps(manifest, indent=2, default=str, allow_nan=False), encoding='utf-8')
                print('Could not create the review ZIP. Preserve this folder instead:', run)



def main() -> None:
    """Configure paths without changing the approved calculation defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--split-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference-results", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lineage")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = replace(
        CONFIG, prediction_csv=Path(args.predictions), demographics_csv=Path(args.metadata),
        split_root=Path(args.split_root), checkpoint=Path(args.checkpoint),
        legacy_results_root=Path(args.reference_results), results_root=Path(args.output_dir),
        augmentation_lineage_csv=Path(args.lineage) if args.lineage else None,
    )
    result = run_statistical_reanalysis(cfg)
    print("Analysis completed:", result)


if __name__ == "__main__":
    main()
