import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# =========================================================
# Bias scan for the four newly trained missing models:
#   lambda=0.05, seed 43/44
#   lambda=0.10, seed 43/44
#
# No training is performed.
# All models are evaluated at the same bias grid.
# =========================================================
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
RESULTS_ROOT = (
    Path("/kaggle/working/dico_four_model_bias_scan")
    / RUN_ID
)

EXPECTED_MODELS = {
    ("0.05", "43"): "lambda_0p05/seed_43/train",
    ("0.05", "44"): "lambda_0p05/seed_44/train",
    ("0.10", "43"): "lambda_0p10/seed_43/train",
    ("0.10", "44"): "lambda_0p10/seed_44/train",
}

PRIMARY_MODEL_ROOT = Path(
    os.environ.get(
        "DICO_ABLATION_ROOT",
        "/kaggle/working/dico_complete_pair_weight_ablation/20261121_085107",
    )
)

DATA_ROOT = Path(
    os.environ.get(
        "DICO_DATA_ROOT",
        "/kaggle/input/datasets/gongbaoxin/dico-nli-dataset/final_data",
    )
)
DEV_PATH = (
    DATA_ROOT
    / "dev/dico_nli_dev_track1_participant_labeled.csv"
)
DEV_REFERENCE_PATH = (
    DATA_ROOT
    / "dev/dico_nli_dev_track1_reference.csv"
)

MAX_LENGTH = 128
INFERENCE_BATCH_SIZE = 4
BIASES = [
    round(value / 10, 1)
    for value in range(-15, 11)
]

METRIC_NAMES = [
    "weighted_f1",
    "soft_cons",
    "hard_cons",
]


def run_stream(command, *, cwd=None, env=None):
    print(
        "\n$",
        " ".join(str(part) for part in command),
        flush=True,
    )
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


MODEL_SEARCH_CACHE = None


def discover_model_dirs():
    print(
        "Searching for missing model paths once under "
        "/kaggle/input and /kaggle/working...",
        flush=True,
    )
    discovered = {}

    for root in (Path("/kaggle/input"), Path("/kaggle/working")):
        if not root.is_dir():
            continue

        for weight_path in root.rglob("model.safetensors"):
            normalized = str(weight_path).replace(
                "\\",
                "/",
            ).lower()

            for key, relative_path in EXPECTED_MODELS.items():
                suffix = (
                    str(relative_path)
                    .replace("\\", "/")
                    .lower()
                )
                if normalized.endswith(
                    suffix + "/model.safetensors"
                ):
                    discovered.setdefault(
                        key,
                        [],
                    ).append(weight_path.parent)

    return discovered


def resolve_model_dir(relative_path):
    global MODEL_SEARCH_CACHE

    relative_path = Path(relative_path)
    direct_path = PRIMARY_MODEL_ROOT / relative_path

    if (direct_path / "model.safetensors").is_file():
        return direct_path

    if MODEL_SEARCH_CACHE is None:
        MODEL_SEARCH_CACHE = discover_model_dirs()

    key = next(
        key
        for key, value in EXPECTED_MODELS.items()
        if Path(value) == relative_path
    )
    candidates = list(
        dict.fromkeys(MODEL_SEARCH_CACHE.get(key, []))
    )

    if len(candidates) == 1:
        return candidates[0]

    if not candidates:
        raise FileNotFoundError(
            f"Cannot find model directory for {relative_path}"
        )

    raise RuntimeError(
        f"Multiple candidates for {relative_path}:\n"
        + "\n".join(str(path) for path in candidates)
    )


for required_path in (DEV_PATH, DEV_REFERENCE_PATH):
    assert required_path.is_file(), (
        f"Missing required data file: {required_path}"
    )

model_dirs = {
    key: resolve_model_dir(path)
    for key, path in EXPECTED_MODELS.items()
}

print("Resolved model directories:")
for (weight_tag, seed), model_dir in model_dirs.items():
    print(
        f" - lambda={weight_tag}, seed={seed}: {model_dir}"
    )


# =========================================================
# Clone repository for official scoring utilities.
# =========================================================
REPO_DIR = Path(
    tempfile.mkdtemp(
        prefix="dico_bias_scan_repo_",
        dir="/kaggle/working",
    )
)

run_stream(
    [
        "git",
        "clone",
        "--depth",
        "1",
        "https://github.com/Kosaki-Onodera/SemEval-2027-Task2-DiCo_NLI.git",
        REPO_DIR,
    ]
)

STARTER_DIR = REPO_DIR / "starter_kit"
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.trainer.helpers.data_reader import label_encoder
from evaluation_functions.io import read_reference_file
from evaluation_functions.metrics import compute_evaluation
from evaluation_functions.validation import validate_reference_records

class_names = [str(label) for label in label_encoder.classes_]
negative_index = class_names.index("NEGATIVE_OTHER")
print("Class order:", class_names)
print("NEGATIVE_OTHER index:", negative_index)


with DEV_PATH.open(
    "r",
    encoding="utf-8",
    newline="",
) as handle:
    dev_rows = list(csv.DictReader(handle))

device = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)
print("Scan device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print(
        "WARNING: CUDA is unavailable. Bias scanning "
        "will be much slower on CPU."
    )

gold_by_id = validate_reference_records(
    read_reference_file(DEV_REFERENCE_PATH)
)


def compute_dev_logits(model_dir):
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        torch_dtype=(
            torch.float16
            if device.type == "cuda"
            else torch.float32
        ),
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )
    separator = tokenizer.sep_token or "[SEP]"

    texts = [
        f"{str(row['text1']).strip()} {separator} "
        f"{str(row['text2']).strip()}"
        for row in dev_rows
    ]
    all_logits = []

    with torch.inference_mode():
        for start in range(
            0,
            len(texts),
            INFERENCE_BATCH_SIZE,
        ):
            batch_texts = texts[
                start:start + INFERENCE_BATCH_SIZE
            ]
            encoded = tokenizer(
                batch_texts,
                padding="max_length",
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            logits = model(**encoded).logits.float()
            all_logits.append(logits.cpu().numpy())

    return np.concatenate(all_logits, axis=0)


def weakly_dominates(candidate, reference):
    return (
        all(
            candidate[name] >= reference[name]
            for name in METRIC_NAMES
        )
        and any(
            candidate[name] > reference[name]
            for name in METRIC_NAMES
        )
    )


def scan_model(logits, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "dev_logits_uncalibrated.npy", logits)
    results = []

    for bias in BIASES:
        adjusted = logits.copy()
        adjusted[:, negative_index] += bias
        predictions = np.argmax(adjusted, axis=1)
        predicted_labels = {
            row["instance_id"]: class_names[int(index)]
            for row, index in zip(dev_rows, predictions)
        }

        tag = (
            f"{bias:+.1f}"
            .replace("+", "p")
            .replace("-", "m")
            .replace(".", "_")
        )
        prediction_path = (
            output_dir / f"predictions_bias_{tag}.csv"
        )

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

            for row in dev_rows:
                writer.writerow(
                    {
                        "instance_id": row["instance_id"],
                        "label": predicted_labels[
                            row["instance_id"]
                        ],
                    }
                )

        report = compute_evaluation(
            gold_by_id,
            predicted_labels,
        )
        payload = report.to_dict()
        negative = payload["classification"]["per_label"][
            "NEGATIVE_OTHER"
        ]

        results.append(
            {
                "bias": bias,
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

        if bias in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0):
            print(
                f"  bias={bias:+.1f}: "
                f"F1={payload['weighted_f1']:.6f}, "
                f"Soft={payload['soft_cons']:.6f}, "
                f"Hard={payload['hard_cons']:.6f}",
                flush=True,
            )

    pareto = [
        row
        for row in results
        if not any(
            weakly_dominates(other, row)
            for other in results
            if other is not row
        )
    ]
    best_balanced = max(
        pareto,
        key=lambda row: (
            min(row[name] for name in METRIC_NAMES),
            row["weighted_f1"],
            row["hard_cons"],
            -abs(row["bias"]),
        ),
    )
    best_f1 = max(
        pareto,
        key=lambda row: (
            row["weighted_f1"],
            min(row[name] for name in METRIC_NAMES),
            row["hard_cons"],
            -abs(row["bias"]),
        ),
    )
    uncalibrated = min(
        results,
        key=lambda row: abs(row["bias"]),
    )

    payload = {
        "all_results": results,
        "pareto_frontier": pareto,
        "uncalibrated": uncalibrated,
        "best_balanced": best_balanced,
        "best_f1_on_pareto_frontier": best_f1,
    }

    (output_dir / "bias_results.json").write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


all_scan_results = {}

for (weight_tag, seed), model_dir in model_dirs.items():
    output_dir = (
        RESULTS_ROOT
        / f"lambda_{weight_tag.replace('.', 'p')}"
        / f"seed_{seed}"
    )

    print(
        f"\n========== Scanning lambda={weight_tag}, seed={seed} =========="
    )
    logits = compute_dev_logits(model_dir)
    scan_payload = scan_model(logits, output_dir)
    scan_payload["model_dir"] = str(model_dir)
    scan_payload["pair_consistency_weight"] = float(weight_tag)
    scan_payload["seed"] = int(seed)
    all_scan_results[
        f"{weight_tag}_seed_{seed}"
    ] = scan_payload

    uncal = scan_payload["uncalibrated"]
    best = scan_payload["best_balanced"]
    best_f1 = scan_payload["best_f1_on_pareto_frontier"]

    print(
        f"Uncalibrated bias=0: "
        f"F1={uncal['weighted_f1']:.6f}, "
        f"Soft={uncal['soft_cons']:.6f}, "
        f"Hard={uncal['hard_cons']:.6f}"
    )
    print(
        f"Best balanced bias={best['bias']:+.1f}: "
        f"F1={best['weighted_f1']:.6f}, "
        f"Soft={best['soft_cons']:.6f}, "
        f"Hard={best['hard_cons']:.6f}"
    )
    print(
        f"Best F1 bias={best_f1['bias']:+.1f}: "
        f"F1={best_f1['weighted_f1']:.6f}, "
        f"Soft={best_f1['soft_cons']:.6f}, "
        f"Hard={best_f1['hard_cons']:.6f}"
    )


(RESULTS_ROOT / "four_model_bias_scan_summary.json").write_text(
    json.dumps(all_scan_results, indent=2) + "\n",
    encoding="utf-8",
)

print("\n========== Four-model bias scan summary ==========")
print(
    "Lambda | Seed | Uncal F1 | Best-bal Bias | "
    "Best-bal F1 | Best-bal Soft | Best-bal Hard"
)

for (weight_tag, seed) in sorted(model_dirs):
    payload = all_scan_results[
        f"{weight_tag}_seed_{seed}"
    ]
    uncal = payload["uncalibrated"]
    best = payload["best_balanced"]
    print(
        f"{weight_tag} | {seed} | "
        f"{uncal['weighted_f1']:.12f} | "
        f"{best['bias']:+.1f} | "
        f"{best['weighted_f1']:.12f} | "
        f"{best['soft_cons']:.12f} | "
        f"{best['hard_cons']:.12f}"
    )

print(f"\n结果目录：{RESULTS_ROOT}")
