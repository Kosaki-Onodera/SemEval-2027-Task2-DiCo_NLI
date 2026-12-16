import csv
import gc
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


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
    / "dico_v3large_hinge_jpc_bias_cv"
)
FOLDS = 5
SEED = 42
SOFT_TOLERANCE = 0.005
HARD_TOLERANCE = 0.005


def resolve_data_file(filename):
    candidates = []

    for root in (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ):
        if root.is_dir():
            candidates.extend(root.rglob(filename))

    candidates = [
        path
        for path in dict.fromkeys(candidates)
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

MODEL_PATH = resolve_model_path()
LOGITS_PATH = resolve_logits_path()

if LOGITS_PATH is None:
    assert MODEL_PATH is not None, (
        "Neither dev_logits.npy nor best_model was found."
    )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    LOGITS_PATH = OUTPUT_ROOT / "dev_logits.npy"

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH),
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
    batches = []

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
            batches.append(
                model(**encoded).logits.float().cpu()
            )

    np.save(
        LOGITS_PATH,
        torch.cat(batches, dim=0).numpy(),
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("Dev logits:", LOGITS_PATH)
print("Base model:", MODEL_PATH)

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

position_by_id = {
    instance_id: position
    for position, instance_id in enumerate(instance_ids)
}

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
            position_by_id[instance_id],
            position_by_id[str(reverse_id)],
            CLASS_TO_INDEX[str(row["label"])],
            CLASS_TO_INDEX[gold_by_id[str(reverse_id)]],
        )
    )

assert pairs, "No reversible pairs were found."

pair_first_positions = np.asarray(
    [first for first, _, _, _ in pairs],
    dtype=np.int64,
)
pair_second_positions = np.asarray(
    [second for _, second, _, _ in pairs],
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


# Keep all directions from the same pair_id in one fold.
group_to_fold = {}
group_ids = sorted(
    {
        str(row.get("pair_id", "")).strip()
        or str(row["instance_id"])
        for row in reference_rows
    }
)

random.Random(SEED).shuffle(group_ids)

for index, group_id in enumerate(group_ids):
    group_to_fold[group_id] = index % FOLDS

instance_fold = np.asarray(
    [
        group_to_fold[
            str(next(
                row
                for row in reference_rows
                if str(row["instance_id"]) == instance_id
            ).get("pair_id", "")).strip()
            or instance_id
        ]
        for instance_id in instance_ids
    ],
    dtype=np.int64,
)

pair_fold = instance_fold[pair_first_positions]
assert np.all(pair_fold == instance_fold[pair_second_positions]), (
    "A reversible pair crossed cross-validation folds."
)

logits = np.load(LOGITS_PATH).astype(np.float64)
assert logits.shape == (len(instance_ids), 4)


def compute_metrics(offsets, positions, pair_mask):
    adjusted = logits + np.asarray(
        offsets,
        dtype=np.float64,
    )
    predictions = np.argmax(adjusted, axis=1)

    gold = gold_indices[positions]
    predicted = predictions[positions]
    confusion = np.bincount(
        gold * 4 + predicted,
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

    first_predictions = predictions[
        pair_first_positions[pair_mask]
    ]
    second_predictions = predictions[
        pair_second_positions[pair_mask]
    ]
    first_gold = pair_first_gold[pair_mask]
    second_gold = pair_second_gold[pair_mask]

    soft_ok = (
        (first_predictions < 3)
        & (
            second_predictions
            == REVERSE_INDEX[first_predictions]
        )
    )
    hard_ok = (
        (first_predictions == first_gold)
        & (second_predictions == second_gold)
    )

    return {
        "weighted_f1": weighted_f1,
        "soft_cons": float(np.mean(soft_ok)),
        "hard_cons": float(np.mean(hard_ok)),
        "negative_f1": float(per_class_f1[3]),
        "instances": int(len(positions)),
        "pairs": int(np.sum(pair_mask)),
    }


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


def scan_offsets(positions, pair_mask):
    base = compute_metrics(
        [0.0, 0.0, 0.0, 0.0],
        positions,
        pair_mask,
    )
    soft_floor = base["soft_cons"] - SOFT_TOLERANCE
    hard_floor = base["hard_cons"] - HARD_TOLERANCE

    coarse_grid = np.round(
        np.arange(-1.0, 1.0001, 0.1),
        2,
    )
    coarse_rows = []

    for backward_offset in coarse_grid:
        for equivalence_offset in coarse_grid:
            for negative_offset in coarse_grid:
                offsets = [
                    float(backward_offset),
                    float(equivalence_offset),
                    0.0,
                    float(negative_offset),
                ]
                metrics = compute_metrics(
                    offsets,
                    positions,
                    pair_mask,
                )
                coarse_rows.append(
                    {
                        "offsets": offsets,
                        **metrics,
                    }
                )

    coarse_best = max(
        coarse_rows,
        key=candidate_key,
    )
    centers = (
        coarse_best["offsets"][0],
        coarse_best["offsets"][1],
        coarse_best["offsets"][3],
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
        for center in centers
    ]

    all_rows = coarse_rows

    for backward_offset in fine_grids[0]:
        for equivalence_offset in fine_grids[1]:
            for negative_offset in fine_grids[2]:
                offsets = [
                    float(backward_offset),
                    float(equivalence_offset),
                    0.0,
                    float(negative_offset),
                ]
                metrics = compute_metrics(
                    offsets,
                    positions,
                    pair_mask,
                )
                all_rows.append(
                    {
                        "offsets": offsets,
                        **metrics,
                    }
                )

    eligible = [
        row
        for row in all_rows
        if (
            row["soft_cons"] >= soft_floor
            and row["hard_cons"] >= hard_floor
        )
    ]

    return base, max(eligible, key=candidate_key)


fold_results = []

for fold in range(FOLDS):
    train_positions = np.where(
        instance_fold != fold
    )[0]
    test_positions = np.where(
        instance_fold == fold
    )[0]
    train_pair_mask = pair_fold != fold
    test_pair_mask = pair_fold == fold

    print(
        f"\n========== Fold {fold + 1}/{FOLDS} =========="
    )
    print(
        f"Calibration instances: {len(train_positions)}, "
        f"held-out instances: {len(test_positions)}"
    )

    train_base, selected = scan_offsets(
        train_positions,
        train_pair_mask,
    )
    test_base = compute_metrics(
        [0.0, 0.0, 0.0, 0.0],
        test_positions,
        test_pair_mask,
    )
    test_calibrated = compute_metrics(
        selected["offsets"],
        test_positions,
        test_pair_mask,
    )

    result = {
        "fold": fold + 1,
        "offsets": selected["offsets"],
        "calibration_base": train_base,
        "calibration_selected": selected,
        "heldout_base": test_base,
        "heldout_calibrated": test_calibrated,
        "heldout_f1_delta": (
            test_calibrated["weighted_f1"]
            - test_base["weighted_f1"]
        ),
    }
    fold_results.append(result)

    print("Offsets:", selected["offsets"])
    print("Held-out base:", test_base)
    print("Held-out calibrated:", test_calibrated)


offset_array = np.asarray(
    [row["offsets"] for row in fold_results],
    dtype=np.float64,
)
f1_deltas = np.asarray(
    [row["heldout_f1_delta"] for row in fold_results]
)

summary = {
    "folds": FOLDS,
    "mean_heldout_f1_delta": float(f1_deltas.mean()),
    "median_heldout_f1_delta": float(np.median(f1_deltas)),
    "folds_improved": int(np.sum(f1_deltas > 0)),
    "offset_mean": offset_array.mean(axis=0).tolist(),
    "offset_std": offset_array.std(axis=0, ddof=0).tolist(),
    "stable": bool(
        np.sum(f1_deltas > 0) >= 4
        and f1_deltas.mean() > 0
    ),
}

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
payload = {
    "summary": summary,
    "fold_results": fold_results,
}
(OUTPUT_ROOT / "pair_grouped_bias_cv.json").write_text(
    json.dumps(payload, indent=2) + "\n",
    encoding="utf-8",
)

print("\n========== Pair-grouped CV summary ==========")
print(json.dumps(summary, indent=2))

print(
    "\nFold | Held-out F1 delta | Selected offsets"
)
for row in fold_results:
    print(
        f"{row['fold']} | "
        f"{row['heldout_f1_delta']:+.6f} | "
        f"{row['offsets']}"
    )

print(
    "\nResults saved to:",
    OUTPUT_ROOT / "pair_grouped_bias_cv.json",
)
