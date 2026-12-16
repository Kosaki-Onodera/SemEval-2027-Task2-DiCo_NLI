import csv
import gc
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# =========================================================
# Weight-space model soup:
#   high-F1 teacher = margin 0.05, epoch 3, bias +0.4
#   consistency teacher = original JPC, bias +0.3
#
# Embedded NEGATIVE biases are removed before averaging.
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
NEGATIVE_INDEX = CLASS_TO_INDEX["NEGATIVE_OTHER"]

ALPHAS = [0.75, 0.70, 0.60]
HIGH_F1_BIAS = float(
    os.environ.get("DICO_HIGH_F1_BIAS", "0.4")
)
JPC_BIAS = float(
    os.environ.get("DICO_JPC_BIAS", "0.3")
)

OUTPUT_ROOT = (
    Path("/kaggle/working")
    / "dico_highf1_jpc_model_soup"
)
BEST_DATASET_ROOT = Path(
    "/kaggle/working/dico_highf1_jpc_model_soup_best_dataset"
)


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


def resolve_model(
    env_name,
    token_groups,
    excluded_tokens=(),
):
    explicit_path = os.environ.get(env_name)
    if explicit_path:
        path = Path(explicit_path)
        assert path.is_dir(), f"Missing model directory: {path}"
        return path

    known_fallbacks = []
    if env_name == "DICO_HIGH_F1_MODEL":
        known_fallbacks.append(
            Path(
                "/kaggle/working/"
                "dico_v3large_hinge_jpc_margin005_best_dataset/"
                "best_model"
            )
        )
    elif env_name == "DICO_JPC_MODEL":
        known_fallbacks.extend(
            [
                Path(
                    "/kaggle/input/datasets/gongbaoxin/"
                    "diconli-deberta-v3large-joint-paircons-bias-v1/"
                    "deberta_v3_large_joint_paironly_5ep_best_export/"
                    "best_model"
                ),
                Path(
                    "/kaggle/input/"
                    "diconli-deberta-v3large-joint-paircons-bias-v1/"
                    "deberta_v3_large_joint_paironly_5ep_best_export/"
                    "best_model"
                ),
            ]
        )

    for fallback in known_fallbacks:
        if (
            fallback.is_dir()
            and (
                (fallback / "model.safetensors").is_file()
                or (fallback / "pytorch_model.bin").is_file()
            )
        ):
            return fallback

    candidates = []
    all_detected = []
    for root in (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ):
        if not root.is_dir():
            continue

        for config_path in root.rglob("config.json"):
            model_dir = config_path.parent
            if not (
                (model_dir / "model.safetensors").is_file()
                or (model_dir / "pytorch_model.bin").is_file()
            ):
                continue

            all_detected.append(model_dir)
            normalized = str(model_dir).lower()
            if any(
                token in normalized
                for token in excluded_tokens
            ):
                continue

            candidates.append(model_dir)

    candidates = list(dict.fromkeys(candidates))
    assert candidates, (
        f"Could not identify {env_name}. Set it explicitly to a "
        "model directory containing model weights. Detected model "
        f"directories: {[str(path) for path in dict.fromkeys(all_detected)]}"
    )

    for token_group in token_groups:
        grouped = [
            path
            for path in candidates
            if any(
                token in str(path).lower()
                for token in token_group
            )
        ]
        if not grouped:
            continue

        input_candidates = [
            path
            for path in grouped
            if str(path).startswith("/kaggle/input/")
        ]
        pool = input_candidates or grouped
        return max(pool, key=lambda path: path.stat().st_mtime)

    raise AssertionError(
        f"No {env_name} candidate matched its preferred path tokens."
    )


def load_state_dict(model_dir):
    model_dir = Path(model_dir)
    safetensors_path = model_dir / "model.safetensors"
    pytorch_path = model_dir / "pytorch_model.bin"

    if safetensors_path.is_file():
        return load_file(
            str(safetensors_path),
            device="cpu",
        )

    assert pytorch_path.is_file(), (
        f"No model weights found in {model_dir}"
    )
    state = torch.load(
        pytorch_path,
        map_location="cpu",
    )
    if "state_dict" in state:
        state = state["state_dict"]
    return state


DEV_PATH = resolve_data_file(
    "dico_nli_dev_track1_participant_labeled.csv"
)
DEV_REFERENCE_PATH = resolve_data_file(
    "dico_nli_dev_track1_reference.csv"
)

HIGH_F1_MODEL = resolve_model(
    "DICO_HIGH_F1_MODEL",
    token_groups=(
        ("margin005",),
        ("high_f1",),
        ("hinge_jpc",),
    ),
    excluded_tokens=(
        "joint-paircons",
        "paironly",
        "seed44",
    ),
)
JPC_MODEL = resolve_model(
    "DICO_JPC_MODEL",
    token_groups=(
        ("joint-paircons",),
        ("paironly",),
        ("paircons",),
        ("jpc",),
    ),
    excluded_tokens=(
        "hinge_jpc",
        "margin005",
    ),
)

print("High-F1 model:", HIGH_F1_MODEL)
print("JPC model:", JPC_MODEL)
print("High-F1 embedded bias:", HIGH_F1_BIAS)
print("JPC embedded bias:", JPC_BIAS)

with DEV_PATH.open("r", encoding="utf-8", newline="") as handle:
    dev_rows = list(csv.DictReader(handle))

with DEV_REFERENCE_PATH.open(
    "r",
    encoding="utf-8",
    newline="",
) as handle:
    reference_rows = list(csv.DictReader(handle))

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
    instance_id: index
    for index, instance_id in enumerate(instance_ids)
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


def compute_metrics(logits, bias):
    adjusted = logits.copy()
    adjusted[:, NEGATIVE_INDEX] += float(bias)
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

    return {
        "weighted_f1": weighted_f1,
        "soft_cons": float(np.mean(soft_ok)),
        "hard_cons": float(np.mean(hard_ok)),
        "negative_f1": float(per_class_f1[NEGATIVE_INDEX]),
        "negative_predicted": int(
            np.sum(predictions == NEGATIVE_INDEX)
        ),
    }


def evaluate_logits(model_dir):
    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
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

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return torch.cat(batches, dim=0).numpy()


high_state = load_state_dict(HIGH_F1_MODEL)
jpc_state = load_state_dict(JPC_MODEL)

assert set(high_state) == set(jpc_state), (
    "The two state dictionaries have different parameter names."
)

classifier_bias_key = "classifier.bias"
assert classifier_bias_key in high_state, (
    "classifier.bias was not found in the state dictionaries."
)

# Remove calibration offsets before spatially averaging model weights.
high_state = {
    key: value.clone()
    for key, value in high_state.items()
}
jpc_state = {
    key: value.clone()
    for key, value in jpc_state.items()
}

high_state[classifier_bias_key][NEGATIVE_INDEX] -= HIGH_F1_BIAS
jpc_state[classifier_bias_key][NEGATIVE_INDEX] -= JPC_BIAS

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
config = AutoConfig.from_pretrained(
    str(HIGH_F1_MODEL)
)
tokenizer = AutoTokenizer.from_pretrained(
    str(HIGH_F1_MODEL),
    local_files_only=True,
)

bias_grid = [step / 10 for step in range(-15, 11)]
all_candidates = []

for alpha in ALPHAS:
    merge_dir = OUTPUT_ROOT / f"alpha_{alpha:.2f}"
    merge_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n========== Merging alpha={alpha:.2f} ==========")

    merged_state = {}
    for key, high_value in high_state.items():
        jpc_value = jpc_state[key]

        if (
            high_value.is_floating_point()
            and jpc_value.is_floating_point()
        ):
            merged_state[key] = (
                alpha * high_value.float()
                + (1.0 - alpha) * jpc_value.float()
            )
        else:
            # Preserve integer/bool buffers from the high-F1 model.
            merged_state[key] = high_value.clone()

    model = AutoModelForSequenceClassification.from_config(
        config
    )
    incompatible = model.load_state_dict(
        merged_state,
        strict=False,
    )
    unexpected_missing = (
        list(incompatible.missing_keys)
        + list(incompatible.unexpected_keys)
    )

    if unexpected_missing:
        print(
            "Non-fatal state-key differences:",
            unexpected_missing,
        )

    model.save_pretrained(str(merge_dir))
    tokenizer.save_pretrained(str(merge_dir))

    del model
    gc.collect()

    logits = evaluate_logits(merge_dir)
    np.save(merge_dir / "dev_logits.npy", logits)

    for bias in bias_grid:
        metrics = compute_metrics(logits, bias)
        row = {
            "alpha": alpha,
            "bias": float(bias),
            "model_dir": str(merge_dir),
            **metrics,
        }
        all_candidates.append(row)

        if abs(bias) < 1e-9 or abs(bias - 0.4) < 1e-9:
            print(
                f"  bias={bias:+.1f} "
                f"F1={metrics['weighted_f1']:.6f} "
                f"Soft={metrics['soft_cons']:.6f} "
                f"Hard={metrics['hard_cons']:.6f}"
            )


metric_names = ["weighted_f1", "soft_cons", "hard_cons"]


def weakly_dominates(candidate, reference):
    return (
        all(candidate[name] >= reference[name] for name in metric_names)
        and any(candidate[name] > reference[name] for name in metric_names)
    )


pareto = [
    row
    for row in all_candidates
    if not any(
        weakly_dominates(other, row)
        for other in all_candidates
        if other is not row
    )
]

best_f1 = max(
    pareto,
    key=lambda row: (
        row["weighted_f1"],
        row["hard_cons"],
        row["soft_cons"],
        -abs(row["bias"]),
    ),
)

eligible = [
    row
    for row in pareto
    if (
        row["soft_cons"] >= 0.8880
        and row["hard_cons"] >= 0.8556
    )
]

if eligible:
    best_combined = max(
        eligible,
        key=lambda row: (
            row["weighted_f1"],
            row["soft_cons"],
            row["hard_cons"],
            -abs(row["bias"]),
        ),
    )
    selection_rule = (
        "Maximize F1 subject to SoftCons >= 0.8880 and "
        "HardCons >= 0.8556"
    )
else:
    best_combined = best_f1
    selection_rule = (
        "No soup met both consistency floors; use maximum F1"
    )

selected = best_combined

(OUTPUT_ROOT / "soup_results.json").write_text(
    json.dumps(
        {
            "alphas": ALPHAS,
            "high_f1_model": str(HIGH_F1_MODEL),
            "jpc_model": str(JPC_MODEL),
            "high_f1_embedded_bias": HIGH_F1_BIAS,
            "jpc_embedded_bias": JPC_BIAS,
            "selection_rule": selection_rule,
            "best_combined": best_combined,
            "best_f1": best_f1,
            "all_candidates": all_candidates,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)

print("\n========== Pareto candidates ==========")
for row in sorted(
    pareto,
    key=lambda item: item["weighted_f1"],
    reverse=True,
):
    print(
        f"alpha={row['alpha']:.2f} "
        f"bias={row['bias']:+.1f} "
        f"F1={row['weighted_f1']:.6f} "
        f"Soft={row['soft_cons']:.6f} "
        f"Hard={row['hard_cons']:.6f} "
        f"NEG-F1={row['negative_f1']:.6f}"
    )

print("\nBest combined:", best_combined)
print("Best F1:", best_f1)


# =========================================================
# Export one selected soup model.
# =========================================================
if BEST_DATASET_ROOT.exists():
    shutil.rmtree(BEST_DATASET_ROOT)

export_model_dir = BEST_DATASET_ROOT / "best_model"
export_model_dir.mkdir(parents=True, exist_ok=True)

selected_merge_dir = Path(selected["model_dir"])
selected_state = load_state_dict(selected_merge_dir)
selected_state[classifier_bias_key][NEGATIVE_INDEX] += float(
    selected["bias"]
)

config = AutoConfig.from_pretrained(
    str(selected_merge_dir)
)
model = AutoModelForSequenceClassification.from_config(
    config
)
model.load_state_dict(selected_state, strict=False)
model.save_pretrained(str(export_model_dir))

tokenizer = AutoTokenizer.from_pretrained(
    str(selected_merge_dir),
    local_files_only=True,
)
tokenizer.save_pretrained(str(export_model_dir))

del model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\n========== Final selected soup ==========")
print(
    f"alpha: {selected['alpha']:.2f} | "
    f"bias: {selected['bias']:+.1f}"
)
print(
    f"Weighted F1: {selected['weighted_f1']:.12f}"
)
print(
    f"SoftCons: {selected['soft_cons']:.12f}"
)
print(
    f"HardCons: {selected['hard_cons']:.12f}"
)
print(f"NEGATIVE F1: {selected['negative_f1']:.12f}")
print(f"\n模型目录：{export_model_dir}")
print(f"Dataset 目录：{BEST_DATASET_ROOT}")
