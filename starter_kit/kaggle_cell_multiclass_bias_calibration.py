import csv
import gc
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# =========================================================
# Multi-class logit bias calibration for the existing model.
#
# The forward-class offset is fixed at zero because a common
# offset across every class does not change argmax.
#
# Searched offsets:
#   BACKWARD_ENTAILMENT
#   EQUIVALENCE
#   NEGATIVE_OTHER
# =========================================================

CLASSES = [
    "BACKWARD_ENTAILMENT",
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
]
CLASS_TO_INDEX = {
    label: index
    for index, label in enumerate(CLASSES)
}
REVERSE_INDEX = np.asarray([2, 1, 0, -1], dtype=np.int64)

RUN_TAG = "dico_v3large_hinge_jpc"
OUTPUT_ROOT = (
    Path("/kaggle/working")
    / "dico_v3large_hinge_jpc_multiclass_bias"
)
BEST_DATASET_ROOT = Path(
    "/kaggle/working/"
    "dico_v3large_hinge_jpc_multiclass_bias_dataset"
)

SOFT_TOLERANCE = 0.005
HARD_TOLERANCE = 0.005


def resolve_data_file(filename):
    preferred = []
    for root in (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ):
        if not root.is_dir():
            continue
        preferred.extend(root.rglob(filename))

    candidates = [
        path
        for path in dict.fromkeys(preferred)
        if path.is_file()
    ]
    assert candidates, f"Could not find {filename!r}."

    final_data_candidates = [
        path
        for path in candidates
        if "final_data" in str(path)
    ]
    return (
        final_data_candidates[0]
        if final_data_candidates
        else candidates[0]
    )


def resolve_logits_path():
    explicit_path = os.environ.get("DICO_LOGITS_PATH")
    if explicit_path:
        path = Path(explicit_path)
        assert path.is_file(), f"Missing logits file: {path}"
        return path

    candidates = []
    for root in (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ):
        if root.is_dir():
            candidates.extend(root.rglob("dev_logits.npy"))

    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        return None

    tagged = [
        path
        for path in candidates
        if RUN_TAG in str(path)
    ]
    pool = tagged or candidates
    return max(pool, key=lambda path: path.stat().st_mtime)


def resolve_model_path():
    explicit_path = os.environ.get("DICO_MODEL_PATH")
    if explicit_path:
        path = Path(explicit_path)
        assert path.is_dir(), f"Missing model directory: {path}"
        return path

    candidates = []
    for root in (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ):
        if not root.is_dir():
            continue
        for config_path in root.rglob("best_model/config.json"):
            model_dir = config_path.parent
            if (
                (model_dir / "model.safetensors").is_file()
                or (model_dir / "pytorch_model.bin").is_file()
            ):
                candidates.append(model_dir)

    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        return None

    input_candidates = [
        path
        for path in candidates
        if str(path).startswith("/kaggle/input/")
    ]
    return (
        max(input_candidates, key=lambda path: path.stat().st_mtime)
        if input_candidates
        else max(candidates, key=lambda path: path.stat().st_mtime)
    )


DEV_PATH = resolve_data_file(
    "dico_nli_dev_track1_participant_labeled.csv"
)
DEV_REFERENCE_PATH = resolve_data_file(
    "dico_nli_dev_track1_reference.csv"
)

with DEV_PATH.open("r", encoding="utf-8", newline="") as handle:
    dev_rows = list(csv.DictReader(handle))

with DEV_REFERENCE_PATH.open(
    "r",
    encoding="utf-8",
    newline="",
) as handle:
    reference_rows = list(csv.DictReader(handle))

MODEL_PATH_FOR_EXPORT = resolve_model_path()
LOGITS_PATH = resolve_logits_path()

if LOGITS_PATH is None:
    assert MODEL_PATH_FOR_EXPORT is not None, (
        "Neither dev_logits.npy nor a best_model directory was found. "
        "Set DICO_LOGITS_PATH or DICO_MODEL_PATH."
    )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    LOGITS_PATH = OUTPUT_ROOT / "dev_logits.npy"

    print("No saved logits found. Inferring from:", MODEL_PATH_FOR_EXPORT)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH_FOR_EXPORT),
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH_FOR_EXPORT),
        torch_dtype=(
            torch.float16
            if device.type == "cuda"
            else torch.float32
        ),
        low_cpu_mem_usage=True,
        device_map={"": 0} if device.type == "cuda" else None,
    )
    model.eval()

    separator = tokenizer.sep_token or "[SEP]"
    texts = [
        f"{str(row['text1']).strip()} {separator} "
        f"{str(row['text2']).strip()}"
        for row in dev_rows
    ]
    logits_batches = []

    with torch.inference_mode():
        for start in range(0, len(texts), 4):
            encoded = tokenizer(
                texts[start:start + 4],
                padding="max_length",
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            encoded = {
                name: value.to(device)
                for name, value in encoded.items()
            }
            logits_batches.append(
                model(**encoded).logits.float().cpu()
            )

    np.save(
        LOGITS_PATH,
        torch.cat(logits_batches, dim=0).numpy(),
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("Dev data:", DEV_PATH)
print("Dev reference:", DEV_REFERENCE_PATH)
print("Dev logits:", LOGITS_PATH)
print("Model for export:", MODEL_PATH_FOR_EXPORT)

gold_by_id = {
    str(row["instance_id"]): str(row["label"])
    for row in reference_rows
}

instance_ids = [
    str(row["instance_id"])
    for row in dev_rows
]
gold_indices = np.asarray(
    [
        CLASS_TO_INDEX[gold_by_id[instance_id]]
        for instance_id in instance_ids
    ],
    dtype=np.int64,
)

pairs = []
for row in reference_rows:
    instance_id = str(row["instance_id"])
    reverse_id = row.get("reverse_pair_id")
    if (
        reverse_id is None
        or str(reverse_id).strip() == ""
        or instance_id >= str(reverse_id)
    ):
        continue
    pairs.append(
        (
            instance_id,
            str(reverse_id),
            CLASS_TO_INDEX[str(row["label"])],
            CLASS_TO_INDEX[gold_by_id[str(reverse_id)]],
        )
    )

assert pairs, "No reversible pairs were found."

position_by_id = {
    instance_id: position
    for position, instance_id in enumerate(instance_ids)
}
pair_first_positions = np.asarray(
    [position_by_id[first] for first, _, _, _ in pairs],
    dtype=np.int64,
)
pair_second_positions = np.asarray(
    [position_by_id[second] for _, second, _, _ in pairs],
    dtype=np.int64,
)
pair_first_gold = np.asarray(
    [first_gold for _, _, first_gold, _ in pairs],
    dtype=np.int64,
)
pair_second_gold = np.asarray(
    [second_gold for _, _, _, second_gold in pairs],
    dtype=np.int64,
)

logits = np.load(LOGITS_PATH).astype(np.float64)
assert logits.shape == (len(instance_ids), 4), (
    f"Unexpected logits shape: {logits.shape}; "
    f"expected {(len(instance_ids), 4)}"
)


def compute_metrics(offsets):
    adjusted = logits + np.asarray(offsets, dtype=np.float64)
    predictions = np.argmax(adjusted, axis=1)

    confusion = np.bincount(
        gold_indices * 4 + predictions,
        minlength=16,
    ).reshape(4, 4)
    true_positive = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)
    denominator = support + predicted_count
    per_class_f1 = np.divide(
        2.0 * true_positive,
        denominator,
        out=np.zeros(4, dtype=np.float64),
        where=denominator > 0,
    )
    weighted_f1 = float(
        np.sum(
            support
            / max(int(support.sum()), 1)
            * per_class_f1
        )
    )
    accuracy = float(
        np.mean(predictions == gold_indices)
    )

    first_predictions = predictions[pair_first_positions]
    second_predictions = predictions[pair_second_positions]
    soft_ok = (
        (first_predictions < 3)
        & (
            second_predictions
            == REVERSE_INDEX[first_predictions]
        )
    )
    hard_ok = (
        (first_predictions == pair_first_gold)
        & (second_predictions == pair_second_gold)
    )

    negative_index = 3
    negative_predicted = int(
        np.sum(predictions == negative_index)
    )

    return {
        "weighted_f1": weighted_f1,
        "soft_cons": float(np.mean(soft_ok)),
        "hard_cons": float(np.mean(hard_ok)),
        "accuracy": accuracy,
        "negative_f1": float(per_class_f1[negative_index]),
        "negative_predicted": negative_predicted,
    }


base_metrics = compute_metrics([0.0, 0.0, 0.0, 0.0])
print("\nUncalibrated metrics:", base_metrics)

soft_floor = (
    base_metrics["soft_cons"] - SOFT_TOLERANCE
)
hard_floor = (
    base_metrics["hard_cons"] - HARD_TOLERANCE
)

print(
    f"Allowed SoftCons floor: {soft_floor:.12f}"
)
print(
    f"Allowed HardCons floor: {hard_floor:.12f}"
)


def candidate_key(row):
    offsets = row["offsets"]
    return (
        row["weighted_f1"],
        row["soft_cons"],
        row["hard_cons"],
        -abs(offsets[0]),
        -abs(offsets[1]),
        -abs(offsets[3]),
    )


def scan(grid):
    rows = []
    for backward_offset in grid:
        for equivalence_offset in grid:
            for negative_offset in grid:
                offsets = [
                    float(backward_offset),
                    float(equivalence_offset),
                    0.0,
                    float(negative_offset),
                ]
                metrics = compute_metrics(offsets)
                rows.append(
                    {
                        "offsets": offsets,
                        **metrics,
                    }
                )
    return rows


coarse_grid = np.round(
    np.arange(-1.0, 1.0001, 0.1),
    2,
)
coarse_rows = scan(coarse_grid)
coarse_best = max(coarse_rows, key=candidate_key)

backward_center, equivalence_center, _, negative_center = (
    coarse_best["offsets"]
)
fine_grids = [
    np.round(
        np.arange(
            center - 0.1,
            center + 0.1001,
            0.02,
        ),
        3,
    )
    for center in (
        backward_center,
        equivalence_center,
        negative_center,
    )
]

fine_rows = []
for backward_offset in fine_grids[0]:
    for equivalence_offset in fine_grids[1]:
        for negative_offset in fine_grids[2]:
            offsets = [
                float(backward_offset),
                float(equivalence_offset),
                0.0,
                float(negative_offset),
            ]
            metrics = compute_metrics(offsets)
            fine_rows.append(
                {
                    "offsets": offsets,
                    **metrics,
                }
            )

all_rows = coarse_rows + fine_rows
best_f1 = max(all_rows, key=candidate_key)

eligible_rows = [
    row
    for row in all_rows
    if (
        row["soft_cons"] >= soft_floor
        and row["hard_cons"] >= hard_floor
    )
]

if eligible_rows:
    best_constrained = max(
        eligible_rows,
        key=candidate_key,
    )
    selection_rule = (
        "Maximize Weighted F1 while keeping SoftCons and "
        "HardCons within 0.005 of the uncalibrated model."
    )
else:
    best_constrained = best_f1
    selection_rule = (
        "No offset satisfied both metric tolerances; "
        "use the maximum-F1 offset."
    )

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
(OUTPUT_ROOT / "calibration_results.json").write_text(
    json.dumps(
        {
            "logits_path": str(LOGITS_PATH),
            "classes": CLASSES,
            "base_metrics": base_metrics,
            "soft_floor": soft_floor,
            "hard_floor": hard_floor,
            "selection_rule": selection_rule,
            "best_f1": best_f1,
            "best_constrained": best_constrained,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)

print("\n========== Best F1 ==========")
print(json.dumps(best_f1, indent=2))

print("\n========== Best constrained ==========")
print(json.dumps(best_constrained, indent=2))

selected = best_constrained
selected_offsets = np.asarray(
    selected["offsets"],
    dtype=np.float64,
)
selected_predictions = np.argmax(
    logits + selected_offsets,
    axis=1,
)
selected_labels = [
    CLASSES[int(index)]
    for index in selected_predictions
]

prediction_path = OUTPUT_ROOT / "best_predictions.csv"
with prediction_path.open(
    "w",
    encoding="utf-8",
    newline="",
) as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["instance_id", "label"],
    )
    writer.writeheader()
    for instance_id, label in zip(
        instance_ids,
        selected_labels,
    ):
        writer.writerow(
            {
                "instance_id": instance_id,
                "label": label,
            }
        )

print("\nPrediction file:", prediction_path)


# =========================================================
# Export one calibrated model.
# =========================================================
checkpoint_candidates = []

if MODEL_PATH_FOR_EXPORT is not None:
    checkpoint_candidates.append(MODEL_PATH_FOR_EXPORT)
else:
    epoch_name = LOGITS_PATH.parent.name
    run_root = (
        LOGITS_PATH.parents[2]
        if len(LOGITS_PATH.parents) >= 3
        else OUTPUT_ROOT
    )

    direct_checkpoint = (
        run_root
        / "train"
        / "checkpoints"
        / epoch_name
    )
    if direct_checkpoint.is_dir():
        checkpoint_candidates.append(direct_checkpoint)

    for root in (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ):
        if not root.is_dir():
            continue
        for config_path in root.rglob(
            f"{epoch_name}/config.json"
        ):
            checkpoint_candidates.append(config_path.parent)

    checkpoint_candidates = [
        path
        for path in dict.fromkeys(checkpoint_candidates)
        if path.is_dir()
    ]

if checkpoint_candidates:
    checkpoint_path = checkpoint_candidates[0]
    print("\nSelected base model:", checkpoint_path)

    if BEST_DATASET_ROOT.exists():
        shutil.rmtree(BEST_DATASET_ROOT)
    export_model_dir = BEST_DATASET_ROOT / "best_model"
    export_model_dir.mkdir(parents=True, exist_ok=True)

    config = AutoConfig.from_pretrained(
        str(checkpoint_path)
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint_path),
        config=config,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    with torch.no_grad():
        model.classifier.bias.add_(
            torch.tensor(
                selected_offsets,
                dtype=model.classifier.bias.dtype,
                device=model.classifier.bias.device,
            )
        )

    model.save_pretrained(str(export_model_dir))
    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint_path),
        local_files_only=True,
    )
    tokenizer.save_pretrained(str(export_model_dir))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Calibrated model:", export_model_dir)
else:
    print(
        "\nNo matching checkpoint was found. "
        "Only calibrated predictions were saved."
    )
