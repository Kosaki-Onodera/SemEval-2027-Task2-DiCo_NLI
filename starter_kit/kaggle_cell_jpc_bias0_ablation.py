import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# =========================================================
# JPC pair-loss ablation
#
# Existing JPC-BC checkpoint:
#   epoch 5, classifier.bias already contains +0.3
#
# This cell subtracts +0.3 to recover the uncalibrated model,
# then evaluates it using bias = 0.
# =========================================================
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
EXPORT_ROOT = (
    Path("/kaggle/working/jpc_epoch5_pairloss_ablation")
    / RUN_ID
)
EXPORT_MODEL_DIR = EXPORT_ROOT / "best_model"
EXPORT_EVAL_DIR = EXPORT_ROOT / "evaluation_bias_0"

EMBEDDED_NEGATIVE_BIAS = 0.3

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


for required_path in (DEV_PATH, DEV_REFERENCE_PATH):
    assert required_path.is_file(), (
        f"Missing required data file: {required_path}"
    )


# =========================================================
# Locate the existing JPC best_model automatically.
# =========================================================
weights = []

for path in Path("/kaggle/input").rglob("model.safetensors"):
    normalized = str(path).lower()

    if (
        "joint" in normalized
        and ("paircons" in normalized or "paironly" in normalized)
        and path.parent.name == "best_model"
    ):
        weights.append(path)

print("找到的 JPC 候选权重：")
for path in weights:
    print(" -", path)

if not weights:
    raise FileNotFoundError(
        "没有找到 JPC joint/pair-only best_model。"
        "请附加 diconli-deberta-v3large-joint-paircons-bias-v1 数据集。"
    )

if len(weights) > 1:
    preferred = [
        path
        for path in weights
        if "epoch_5" in str(path).lower()
        or "5ep" in str(path).lower()
    ]
    weights = preferred or weights

assert len(weights) == 1, (
    "仍存在多个 JPC 候选，请只保留 epoch 5 权重：\n"
    + "\n".join(str(path) for path in weights)
)

SOURCE_MODEL_DIR = weights[0].parent
print("\n使用 JPC 权重：", SOURCE_MODEL_DIR)


# =========================================================
# Recover uncalibrated JPC epoch-5 weights.
# =========================================================
config = AutoConfig.from_pretrained(
    str(SOURCE_MODEL_DIR),
    local_files_only=True,
)

label2id = {
    str(label).upper(): int(index)
    for label, index in getattr(config, "label2id", {}).items()
}

negative_id = label2id.get("NEGATIVE_OTHER", 3)

model = AutoModelForSequenceClassification.from_pretrained(
    str(SOURCE_MODEL_DIR),
    config=config,
    torch_dtype=torch.float32,
    local_files_only=True,
)

classifier = model.classifier
assert hasattr(classifier, "bias"), (
    "model.classifier 没有 bias，无法恢复未校准状态。"
)

bias_before = float(classifier.bias[negative_id].item())

with torch.no_grad():
    classifier.bias[negative_id] -= EMBEDDED_NEGATIVE_BIAS

bias_after = float(classifier.bias[negative_id].item())

print("\nNEGATIVE_OTHER classifier bias：")
print(f"  before: {bias_before:+.8f}")
print(f"  remove: {-EMBEDDED_NEGATIVE_BIAS:+.8f}")
print(f"  after:  {bias_after:+.8f}")

EXPORT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
model.save_pretrained(str(EXPORT_MODEL_DIR))

tokenizer = AutoTokenizer.from_pretrained(
    str(SOURCE_MODEL_DIR),
    local_files_only=True,
)
tokenizer.save_pretrained(str(EXPORT_MODEL_DIR))

metadata = {
    "system": "JPC",
    "checkpoint": "epoch 5",
    "evaluation_bias": 0.0,
    "embedded_negative_bias_removed": EMBEDDED_NEGATIVE_BIAS,
    "classifier_negative_bias_before": bias_before,
    "classifier_negative_bias_after": bias_after,
    "source_model_dir": str(SOURCE_MODEL_DIR),
}

(EXPORT_ROOT / "ablation_model_metadata.json").write_text(
    json.dumps(metadata, indent=2) + "\n",
    encoding="utf-8",
)


# =========================================================
# Clone the repository for the official scorer.
# =========================================================
REPO_DIR = Path(
    tempfile.mkdtemp(
        prefix="dico_jpc_ablation_repo_",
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

# =========================================================
# Direct inference and official scoring.
# This avoids depending on evaluator CLI argument versions.
# =========================================================
EXPORT_EVAL_DIR.mkdir(parents=True, exist_ok=True)

STARTER_DIR = REPO_DIR / "starter_kit"

if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.trainer.helpers.data_reader import label_encoder

class_names = [str(label) for label in label_encoder.classes_]
print("Inference label order:", class_names)

with DEV_PATH.open(
    "r",
    encoding="utf-8",
    newline="",
) as handle:
    dev_rows = list(csv.DictReader(handle))

required_dev_columns = {
    "instance_id",
    "text1",
    "text2",
}
missing_dev_columns = (
    required_dev_columns
    - set(dev_rows[0].keys() if dev_rows else [])
)
assert not missing_dev_columns, (
    f"Dev missing columns: {missing_dev_columns}"
)

device = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)
inference_model = AutoModelForSequenceClassification.from_pretrained(
    str(EXPORT_MODEL_DIR),
    torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    low_cpu_mem_usage=True,
)
inference_model.to(device)
inference_model.eval()

inference_tokenizer = AutoTokenizer.from_pretrained(
    str(EXPORT_MODEL_DIR),
    local_files_only=True,
)

separator = inference_tokenizer.sep_token or "[SEP]"
texts = [
    f"{str(row['text1']).strip()} {separator} "
    f"{str(row['text2']).strip()}"
    for row in dev_rows
]

predicted_names = []
batch_size = 4

with torch.inference_mode():
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        encoded = inference_tokenizer(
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
        logits = inference_model(**encoded).logits.float()
        predictions = torch.argmax(logits, dim=-1).cpu().tolist()

        for index in predictions:
            predicted_names.append(class_names[index])

prediction_path = EXPORT_EVAL_DIR / "predictions_bias_0.csv"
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
    for row, label in zip(dev_rows, predicted_names):
        writer.writerow(
            {
                "instance_id": row["instance_id"],
                "label": label,
            }
        )

from evaluation_functions import score_files

report = score_files(
    DEV_REFERENCE_PATH,
    prediction_path,
    output_dir=EXPORT_EVAL_DIR,
    write_outputs=True,
)

payload = report.to_dict()
negative = payload["classification"]["per_label"]["NEGATIVE_OTHER"]
result = {
    "weighted_f1": payload["weighted_f1"],
    "soft_cons": payload["soft_cons"],
    "hard_cons": payload["hard_cons"],
    "accuracy": payload["classification"]["accuracy"],
    "negative_precision": negative["precision"],
    "negative_recall": negative["recall"],
    "negative_f1": negative["f1"],
    "negative_predicted": negative["predicted"],
}

output = {
    **metadata,
    "weighted_f1": result["weighted_f1"],
    "soft_cons": result["soft_cons"],
    "hard_cons": result["hard_cons"],
    "accuracy": result["accuracy"],
    "negative_precision": result["negative_precision"],
    "negative_recall": result["negative_recall"],
    "negative_f1": result["negative_f1"],
    "negative_predicted": result["negative_predicted"],
    "model_dir": str(EXPORT_MODEL_DIR),
    "evaluation_dir": str(EXPORT_EVAL_DIR),
}

(EXPORT_ROOT / "jpc_epoch5_bias0_result.json").write_text(
    json.dumps(output, indent=2) + "\n",
    encoding="utf-8",
)

print("\n========== JPC Pair Loss 消融结果 ==========")
print("System: JPC")
print("Checkpoint: epoch 5")
print("Bias: 0")
print("Pair consistency weight: 0.05")
print(f"Weighted F1: {result['weighted_f1']:.12f}")
print(f"SoftCons:    {result['soft_cons']:.12f}")
print(f"HardCons:    {result['hard_cons']:.12f}")
print(
    f"NEGATIVE F1: {result['negative_f1']:.12f} | "
    f"precision={result['negative_precision']:.12f} | "
    f"recall={result['negative_recall']:.12f} | "
    f"predicted={result['negative_predicted']}"
)
print(f"\n模型目录：{EXPORT_MODEL_DIR}")
print(f"结果目录：{EXPORT_ROOT}")
