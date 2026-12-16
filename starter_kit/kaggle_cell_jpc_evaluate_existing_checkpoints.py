import csv
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path


# =========================================================
# Continue after training has already finished.
# This cell does not train. It evaluates existing checkpoints,
# selects the best group, exports one model and creates a
# dataset-ready output directory.
# =========================================================

RUN_NAME = "dico_v3large_hinge_jpc_margin003"


def resolve_data_file(filename):
    for search_root in (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ):
        if not search_root.is_dir():
            continue
        for candidate in search_root.rglob(filename):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Could not find {filename!r}.")


if "TRAIN_OUTPUT" not in globals():
    train_candidates = sorted(
        Path("/kaggle/working").glob(
            f"{RUN_NAME}/*/train/checkpoints/epoch_*"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    assert train_candidates, "No hinge-JPC checkpoint directories found."
    TRAIN_OUTPUT = train_candidates[0].parents[1]

if "STARTER_DIR" not in globals():
    starter_candidates = sorted(
        Path("/kaggle/working").glob(
            "dico_hinge_jpc_repo_*/starter_kit"
        ),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    assert starter_candidates, "No cloned starter_kit directory found."
    STARTER_DIR = starter_candidates[0]

if "REPO_DIR" not in globals():
    REPO_DIR = Path(STARTER_DIR).parent
if "DEV_PATH" not in globals():
    DEV_PATH = resolve_data_file(
        "dico_nli_dev_track1_participant_labeled.csv"
    )
if "DEV_REFERENCE_PATH" not in globals():
    DEV_REFERENCE_PATH = resolve_data_file(
        "dico_nli_dev_track1_reference.csv"
    )
if "OUTPUT_ROOT" not in globals():
    OUTPUT_ROOT = Path(TRAIN_OUTPUT).parent
if "RUN_NAME" not in globals():
    RUN_NAME = "dico_v3large_hinge_jpc_margin003"
if "BEST_DATASET_ROOT" not in globals():
    BEST_DATASET_ROOT = (
        Path("/kaggle/working") / f"{RUN_NAME}_best_dataset"
    )
if "MAX_LENGTH" not in globals():
    MAX_LENGTH = 128
if "EPOCHS" not in globals():
    EPOCHS = 10
if "SEED" not in globals():
    SEED = 42
if "PAIR_WEIGHT_MAX" not in globals():
    PAIR_WEIGHT_MAX = 0.02
if "PAIR_WEIGHT_FINAL" not in globals():
    PAIR_WEIGHT_FINAL = 0.005
if "LLRD_DECAY" not in globals():
    LLRD_DECAY = 0.9
if "EMA_DECAY" not in globals():
    EMA_DECAY = 0.995


def run_stream(command, *, cwd=None, env=None):
    print("\n$", " ".join(str(part) for part in command), flush=True)
    process = subprocess.Popen(
        [str(part) for part in command],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"Command failed with exit code {return_code}"
        )


env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"
env.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True",
)

TRAIN_OUTPUT = Path(TRAIN_OUTPUT)
STARTER_DIR = Path(STARTER_DIR)
REPO_DIR = Path(REPO_DIR)
DEV_PATH = Path(DEV_PATH)
DEV_REFERENCE_PATH = Path(DEV_REFERENCE_PATH)
BEST_DATASET_ROOT = Path(BEST_DATASET_ROOT)

import gc

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from evaluation_functions import score_files
from src.trainer.helpers.data_reader import label_encoder

class_names = [str(label) for label in label_encoder.classes_]
negative_index = class_names.index("NEGATIVE_OTHER")

with DEV_PATH.open("r", encoding="utf-8", newline="") as handle:
    dev_rows = list(csv.DictReader(handle))


def evaluate_checkpoint(model_dir, eval_dir, biases):
    model_dir = Path(model_dir)
    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    compute_dtype = (
        torch.float16 if device.type == "cuda" else torch.float32
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        torch_dtype=compute_dtype,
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
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {
                name: value.to(device)
                for name, value in encoded.items()
            }
            logits_batches.append(
                model(**encoded).logits.float().cpu()
            )

    logits = torch.cat(logits_batches, dim=0).numpy()
    np.save(eval_dir / "dev_logits.npy", logits)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rows = []
    for bias in biases:
        adjusted_logits = logits.copy()
        adjusted_logits[:, negative_index] += float(bias)
        predictions = np.argmax(adjusted_logits, axis=1)
        predicted_labels = [
            class_names[int(index)]
            for index in predictions
        ]

        tag = (
            f"{bias:+.2f}"
            .replace("+", "p")
            .replace("-", "m")
            .replace(".", "_")
        )
        prediction_path = eval_dir / f"predictions_bias_{tag}.csv"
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
            for row, label in zip(dev_rows, predicted_labels):
                writer.writerow(
                    {
                        "instance_id": row["instance_id"],
                        "label": label,
                    }
                )

        report = score_files(
            DEV_REFERENCE_PATH,
            prediction_path,
            write_outputs=False,
        )
        payload = report.to_dict()
        negative = payload["classification"]["per_label"][
            "NEGATIVE_OTHER"
        ]
        rows.append(
            {
                "bias": float(bias),
                "weighted_f1": payload["weighted_f1"],
                "soft_cons": payload["soft_cons"],
                "hard_cons": payload["hard_cons"],
                "accuracy": payload["classification"]["accuracy"],
                "negative_precision": negative["precision"],
                "negative_recall": negative["recall"],
                "negative_f1": negative["f1"],
                "negative_predicted": negative["predicted"],
                "prediction_path": str(prediction_path),
            }
        )

    (eval_dir / "bias_results.json").write_text(
        json.dumps(rows, indent=2) + "\n",
        encoding="utf-8",
    )
    with (eval_dir / "bias_results.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    return rows

checkpoint_root = TRAIN_OUTPUT / "checkpoints"
checkpoints = sorted(
    checkpoint_root.glob("epoch_*"),
    key=lambda path: int(path.name.split("_")[-1]),
)
assert checkpoints, f"No checkpoints found under {checkpoint_root}"

bias_values = [step / 10 for step in range(-15, 11)]
all_candidates = []
evaluation_root = OUTPUT_ROOT / "checkpoint_bias_evaluation"

for checkpoint in checkpoints:
    epoch_number = int(checkpoint.name.split("_")[-1])
    evaluation_dir = evaluation_root / checkpoint.name

    print(
        f"\n========== Evaluating checkpoint epoch "
        f"{epoch_number}/{EPOCHS} =========="
    )

    try:
        rows = evaluate_checkpoint(
            checkpoint,
            evaluation_dir,
            bias_values,
        )
        for row in rows:
            row["epoch"] = epoch_number
            row["checkpoint"] = str(checkpoint)
            all_candidates.append(row)

        (OUTPUT_ROOT / "all_bias_candidates.partial.json").write_text(
            json.dumps(all_candidates, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception:
        print(
            f"Checkpoint epoch {epoch_number} evaluation failed; "
            "continuing with other checkpoints.",
            flush=True,
        )
        traceback.print_exc()

assert all_candidates, "No checkpoint could be evaluated."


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

best_balanced = max(
    pareto,
    key=lambda row: (
        min(row[name] for name in metric_names),
        row["weighted_f1"],
        row["hard_cons"],
        -abs(row["bias"]),
    ),
)
best_f1 = max(
    pareto,
    key=lambda row: (
        row["weighted_f1"],
        row["hard_cons"],
        row["soft_cons"],
        -abs(row["bias"]),
    ),
)

config_payload = {
    "seed": SEED,
    "epochs": EPOCHS,
    "pair_consistency_weight_max": PAIR_WEIGHT_MAX,
    "pair_consistency_weight_final": PAIR_WEIGHT_FINAL,
    "llrd_decay": LLRD_DECAY,
    "ema_decay": EMA_DECAY,
}

selection = {
    "selection_rule": (
        "Pareto maximin; exported model uses best_balanced"
    ),
    "best_balanced": best_balanced,
    "best_f1_on_pareto_frontier": best_f1,
    "configuration": config_payload,
}

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
(OUTPUT_ROOT / "all_bias_candidates.json").write_text(
    json.dumps(all_candidates, indent=2) + "\n",
    encoding="utf-8",
)
(OUTPUT_ROOT / "selection.json").write_text(
    json.dumps(selection, indent=2) + "\n",
    encoding="utf-8",
)

print("\n========== Pareto candidates ==========")
for row in sorted(
    pareto,
    key=lambda item: item["weighted_f1"],
    reverse=True,
):
    print(
        f"epoch={row['epoch']:02d} "
        f"bias={row['bias']:+.1f} "
        f"F1={row['weighted_f1']:.6f} "
        f"Soft={row['soft_cons']:.6f} "
        f"Hard={row['hard_cons']:.6f} "
        f"NEG-F1={row['negative_f1']:.6f}"
    )

print("\nBest balanced:", best_balanced)
print("Best F1:", best_f1)


# Export one final single model.
if BEST_DATASET_ROOT.exists():
    shutil.rmtree(BEST_DATASET_ROOT)
BEST_DATASET_ROOT.mkdir(parents=True, exist_ok=True)

best_checkpoint = Path(best_balanced["checkpoint"])
export_model_dir = BEST_DATASET_ROOT / "best_model"
export_model_dir.mkdir(parents=True, exist_ok=True)

config = AutoConfig.from_pretrained(str(best_checkpoint))
model = AutoModelForSequenceClassification.from_pretrained(
    str(best_checkpoint),
    config=config,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
)

negative_id = class_names.index("NEGATIVE_OTHER")
with torch.no_grad():
    model.classifier.bias[negative_id] += float(
        best_balanced["bias"]
    )

model.save_pretrained(str(export_model_dir))
tokenizer = AutoTokenizer.from_pretrained(
    str(best_checkpoint),
    local_files_only=True,
)
tokenizer.save_pretrained(str(export_model_dir))

export_config = {
    "selected_result": best_balanced,
    "best_f1_on_pareto_frontier": best_f1,
    "training": config_payload,
    "bias_embedded_in_classifier": True,
}
(OUTPUT_ROOT / "best_model_selection.json").write_text(
    json.dumps(export_config, indent=2) + "\n",
    encoding="utf-8",
)

del model
gc.collect()

print("\n========== Final selected model ==========")
print(
    f"epoch: {best_balanced['epoch']} | "
    f"bias: {best_balanced['bias']:+.1f}"
)
print(
    f"Weighted F1: "
    f"{best_balanced['weighted_f1']:.12f}"
)
print(
    f"SoftCons: "
    f"{best_balanced['soft_cons']:.12f}"
)
print(
    f"HardCons: "
    f"{best_balanced['hard_cons']:.12f}"
)
print(f"\n模型目录：{export_model_dir}")
print(f"用于创建 Kaggle Dataset 的目录：{BEST_DATASET_ROOT}")
