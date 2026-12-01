#!/usr/bin/env python3
"""
Center B external validation following the MSAC-Net paper protocol (Table VI).

Protocol (paper, Section IV-A "Training Settings"):
    "Using a fixed random seed of 47, Center B was divided into five
     disjoint subsets, each evaluated once by a corresponding Center A model."

This differs from external_validation.py, which ensembles all 5 Center A
models on the FULL Center B cohort (soft voting). Here:
    - Center B patients are split into 5 MUTUALLY EXCLUSIVE subsets (seed 47).
    - Subset k is evaluated ONLY by Center A fold k -> each patient scored once.
    - The 5 subset results are summarized as mean +/- variation, matching
      the paper's Table VI (which reports the arithmetic mean across subsets).

Usage:
    python src/external_validation_five_subsets.py \
        --checkpoint_root /path/to/training/output \
        --config_path configs/external_config.yaml \
        --backbone ResNet50 \
        --modalities mg,us,clinical \
        --use_seg \
        --calibration_bins 5 \
        --output_dir /path/to/results

If the exact patient->subset assignment used in the paper is available, pass it
via --subsets_json (a dict {subset_index: [patient_id, ...]} or a list of lists);
this overrides the seed-47 split and guarantees an exact match to the paper.
"""

import argparse
import csv
import datetime
import json
import os
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import yaml
from torch.utils.data import DataLoader

# Make `src` importable when running from repo root or from src/.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from dataloader.load_data import MyDataset
from external_validation import (
    METRIC_NAMES,
    apply_threshold_strategy,
    build_model,
    compute_reliability_arrays,
    load_checkpoint,
    load_fold_threshold,
    run_inference,
    save_external_mean_fold_roc,
    save_reliability_csv,
    summarize_fold_metrics,
)

# Paper Table VI columns (REC == Rec == sensitivity for the positive class).
EXTERNAL_METRICS = ["AUC", "ACC", "REC", "PRE", "F1", "ECE", "MCE", "NLL", "Brier"]
_METRIC_KEY = {"REC": "Rec", "AUC": "AUC", "ACC": "ACC", "PRE": "PRE", "F1": "F1",
               "ECE": "ECE", "MCE": "MCE", "NLL": "NLL", "Brier": "Brier"}


def parse_args():
    p = argparse.ArgumentParser(description="Center B five-subset external validation (paper Table VI protocol)")
    p.add_argument("--checkpoint_root", type=str, required=True,
                   help="K-fold training output dir containing fold_*/best_model.pth and best_metrics.txt")
    p.add_argument("--config_path", type=str, default="configs/external_config.yaml",
                   help="External dataset config YAML")
    p.add_argument("--backbone", type=str, default="ResNet50",
                   choices=["ResNet50", "DenseNet121", "InceptionV3", "VGG16", "ViT-B_16"])
    p.add_argument("--num_classes", type=int, default=2)
    p.add_argument("--modalities", type=str, default="mg,us,clinical")
    p.add_argument("--use_seg", action="store_true")
    p.add_argument("--disable_cross_modal_fusion", action="store_true")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--num_folds", type=int, default=5,
                   help="Number of disjoint Center B subsets (and Center A models), default 5")
    p.add_argument("--seed", type=int, default=47,
                   help="Random seed for the disjoint subset split, default 47 (paper)")
    p.add_argument("--subsets_json", type=str, default=None,
                   help="Optional JSON with the exact patient->subset assignment "
                        "(list of lists, or dict {subset_index: [patient_id,...]}). "
                        "Overrides --seed when provided.")
    p.add_argument("--positive_label", type=int, default=0, choices=[0, 1],
                   help="Positive class for SEN/SPE/AUC. 0=Luminal, 1=non-Luminal")
    p.add_argument("--calibration_bins", type=int, default=5,
                   help="Equal-width bins for ECE/MCE (paper uses 5, Fig. 6)")
    p.add_argument("--threshold_strategy", type=str, default="fixed",
                   choices=["fixed", "youden"],
                   help="Fixed = locked training-fold threshold (paper); youden = re-tuned on the subset (debug only)")
    p.add_argument("--output_dir", type=str, default=None)
    return p.parse_args()


def resolve_clinical_path(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    clinical_path = config.get("clinical_dir", "")
    if not os.path.isabs(clinical_path):
        clinical_path = os.path.join(os.path.dirname(os.path.abspath(config_path)),
                                     os.path.basename(clinical_path))
    return config, clinical_path


def assign_subsets(patient_ids, num_folds, seed, subsets_json=None):
    """Return list of lists: subset_index -> [patient_id, ...], mutually exclusive."""
    if subsets_json:
        with open(subsets_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            subsets = [list(data[str(i)]) for i in range(num_folds)]
        else:
            subsets = [list(s) for s in data]
        assigned = [pid for s in subsets for pid in s]
        if len(assigned) != len(set(assigned)):
            raise ValueError("subsets_json contains duplicate patient ids (subsets must be disjoint).")
        missing = set(patient_ids) - set(assigned)
        extra = set(assigned) - set(patient_ids)
        if missing or extra:
            raise ValueError(f"subsets_json mismatch: missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}")
        print(f"Loaded {len(subsets)} subsets from {subsets_json} (overrides --seed).")
        return subsets

    # Paper default: deterministic permutation with seed, then near-equal disjoint split.
    rng = np.random.RandomState(seed)
    perm = np.asarray(patient_ids)[rng.permutation(len(patient_ids))]
    subsets = [list(x) for x in np.array_split(perm, num_folds)]
    print(f"Split {len(patient_ids)} patients into {num_folds} disjoint subsets with seed={seed}.")
    return subsets


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.output_dir is None:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = os.path.join(args.checkpoint_root, f"external_five_subsets_{ts}")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "run_arguments.json"), "w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    print(f"Output directory: {args.output_dir}")

    config, clinical_path = resolve_clinical_path(args.config_path)
    with open(clinical_path, "r", encoding="utf-8") as f:
        clinical_infos = json.load(f)
    by_id = {info["id"]: info for info in clinical_infos}
    patient_ids = [info["id"] for info in clinical_infos]
    print(f"Center B cohort: {len(clinical_infos)} patients, "
          f"labels={dict(sorted(Counter(i['label'] for i in clinical_infos).items()))}")

    subsets = assign_subsets(patient_ids, args.num_folds, args.seed, args.subsets_json)
    for k, ids in enumerate(subsets, start=1):
        print(f"  subset {k}: n={len(ids)}, "
              f"labels={dict(sorted(Counter(by_id[p]['label'] for p in ids).items()))}")

    # Save the split for reproducibility.
    with open(os.path.join(args.output_dir, "centerB_subsets.json"), "w") as f:
        json.dump({str(k + 1): ids for k, ids in enumerate(subsets)}, f, indent=2, ensure_ascii=False)

    modalities_list = [m.strip().lower() for m in args.modalities.split(",") if m.strip()]
    model_args = SimpleNamespace(
        modalities=args.modalities, backbone=args.backbone,
        num_classes=args.num_classes,
        disable_cross_modal_fusion=args.disable_cross_modal_fusion,
    )

    subset_logits = {}       # subset_index -> {"logits", "labels", "probs", "patient_ids"}
    subset_metrics = []      # list of metric dicts, one per subset

    for k in range(1, args.num_folds + 1):
        ids = subsets[k - 1]
        subset_infos = [by_id[p] for p in ids]
        print(f"\n=== Subset {k}/{args.num_folds} (evaluated by Center A fold {k}) ===")

        if not subset_infos:
            print("  Empty subset, skipped.")
            continue

        fold_dir = os.path.join(args.checkpoint_root, f"fold_{k}")
        ckpt = os.path.join(fold_dir, "best_model.pth")
        if not os.path.exists(ckpt):
            alt = os.path.join(fold_dir, "fallback_model.pth")
            if os.path.exists(alt):
                ckpt = alt
        if not os.path.exists(ckpt):
            print(f"  ERROR: no checkpoint for fold {k} under {fold_dir}, skipping subset {k}.")
            continue

        threshold = load_fold_threshold(args.checkpoint_root, k)
        dataset = MyDataset(subset_infos, args.config_path, use_seg=args.use_seg, is_train=False)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

        model = load_checkpoint(build_model(model_args, device), ckpt, device)
        logits, labels = run_inference(model, loader, device, modalities_list, args.use_seg)
        probs = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=1).numpy()

        if args.threshold_strategy == "youden":
            # Debug only: re-tunes a threshold on the subset; not the paper protocol.
            from external_validation import find_best_youden_threshold
            thr = find_best_youden_threshold(labels, probs[:, args.positive_label],
                                             positive_label=args.positive_label)
        else:
            thr = threshold  # locked training-fold threshold

        metrics, preds, used_thr = apply_threshold_strategy(
            labels, np.argmax(probs, axis=1), probs[:, args.positive_label],
            positive_label=args.positive_label,
            threshold_strategy="fixed", threshold_value=thr,
            logits=logits, calibration_bins=args.calibration_bins,
        )
        subset_metrics.append(metrics)
        subset_logits[k] = {"logits": logits, "labels": labels, "probs": probs,
                            "patient_ids": ids, "preds": preds, "threshold": used_thr}
        torch.save(subset_logits[k], os.path.join(args.output_dir, f"subset_{k}_logits.pt"))

        print(f"  threshold={used_thr:.6f}  "
              + "  ".join(f"{m}={metrics[_METRIC_KEY.get(m, m)]:.4f}" for m in EXTERNAL_METRICS))

    if not subset_metrics:
        print("ERROR: no valid subsets evaluated. Aborting.")
        sys.exit(1)

    # ---- Aggregate across the 5 subsets (paper Table VI: mean +/- variation) ----
    summary = summarize_fold_metrics(subset_metrics, list(METRIC_NAMES) + ["BACC", "GMEAN"])
    summary_path = os.path.join(args.output_dir, "summary_five_subsets.csv")
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Metric", "Mean", "Std", "CI95_Low", "CI95_High"])
        for row in summary:
            w.writerow([row["Metric"], row["Mean"], row["Std"], row["CI95_Low"], row["CI95_High"]])
    print(f"\nSaved subset summary: {summary_path}")

    # Paper-facing table: only Table VI columns.
    tablevi_path = os.path.join(args.output_dir, "tableVI_metrics.csv")
    with open(tablevi_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Metric", "Mean", "Std"])
        for m in EXTERNAL_METRICS:
            row = next(r for r in summary if r["Metric"] == _METRIC_KEY.get(m, m))
            w.writerow([m, row["Mean"], row["Std"]])
    print(f"Saved Table VI-format metrics: {tablevi_path}")

    print("\n=== Center B (5 disjoint subsets) summary — paper Table VI ===")
    for m in EXTERNAL_METRICS:
        row = next(r for r in summary if r["Metric"] == _METRIC_KEY.get(m, m))
        print(f"  {m:8s}: {row['Mean']:.4f} +/- {row['Std']:.4f}")

    # Per-subset predictions (each patient appears exactly once across all files).
    for k, data in subset_logits.items():
        arrays = compute_reliability_arrays(data["logits"], data["labels"], positive_label=args.positive_label)
        csv_path = os.path.join(args.output_dir, f"subset_{k}_predictions.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["patient_id", "subset", "label", "pred_label", "correct",
                        "confidence", "positive_score", "decision_threshold"])
            probs = data["probs"]
            for idx, pid in enumerate(data["patient_ids"]):
                w.writerow([pid, k, int(data["labels"][idx]), int(data["preds"][idx]),
                            int(arrays["correct"][idx]), float(arrays["confidences"][idx]),
                            float(probs[idx, args.positive_label]), float(data["threshold"])])
        save_reliability_csv(data["logits"], data["labels"], args.output_dir,
                             prefix=f"subset_{k}", positive_label=args.positive_label)

    # Mean ROC across the 5 subsets (each subset scored by its own model).
    save_external_mean_fold_roc(
        fold_logits_dict={k: {"probs": v["probs"], "labels": v["labels"]}
                          for k, v in subset_logits.items()},
        folds_to_eval=list(subset_logits.keys()),
        save_dir=args.output_dir, positive_label=args.positive_label, num_points=101,
    )

    print(f"\nAll results saved to: {args.output_dir}")
    print("Note: this script scores each Center B patient exactly once (by one Center A model), "
          "matching the paper's Table VI protocol.")


if __name__ == "__main__":
    main()
