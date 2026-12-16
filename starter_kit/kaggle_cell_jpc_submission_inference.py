import csv
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# =========================================================
# JPC-BC submission inference
#
# Saved configuration:
#   DeBERTa-v3-large
#   epoch 5
#   pair consistency weight 0.05
#   NEGATIVE_OTHER bias +0.3 already folded into the model
#
# Output:
#   CSV with exactly two columns: instance_id,label
# =========================================================
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = Path(
    f"/kaggle/working/jpc_submission_{RUN_ID}"
)
OUTPUT_CSV = OUTPUT_DIR / "predictions.csv"

MAX_LENGTH = 128
BATCH_SIZE = 8

DATA_ROOT = Path(
    os.environ.get(
        "DICO_DATA_ROOT",
        "/kaggle/input/datasets/gongbaoxin/dico-nli-dataset/final_data",
    )
)

# 默认生成 Dev 预测；提交 CodaBench 当前 phase 时，
# 把这里改成当前 phase 实际提供的 participant 文件。
INPUT_PATH = Path(
    os.environ.get(
        "DICO_INPUT_PATH",
        str(
            DATA_ROOT
            / "dev/dico_nli_dev_track1_participant_labeled.csv"
        ),
    )
)

CLASS_NAMES = [
    "BACKWARD_ENTAILMENT",
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
]


def find_jpc_model():
    expected_path = Path(
        "/kaggle/input/datasets/gongbaoxin/"
        "diconli-deberta-v3large-joint-paircons-bias-v1/"
        "deberta_v3_large_joint_paironly_5ep_best_export/"
        "best_model"
    )

    if (expected_path / "model.safetensors").is_file():
        return expected_path

    candidates = []

    for root in (Path("/kaggle/input"), Path("/kaggle/working")):
        if not root.is_dir():
            continue

        for weight_path in root.rglob("model.safetensors"):
            normalized = str(weight_path).replace(
                "\\",
                "/",
            ).lower()
            if (
                "joint" in normalized
                and (
                    "paircons" in normalized
                    or "paironly" in normalized
                )
                and weight_path.parent.name == "best_model"
            ):
                candidates.append(weight_path.parent)

    unique_candidates = list(dict.fromkeys(candidates))

    if len(unique_candidates) == 1:
        return unique_candidates[0]

    if not unique_candidates:
        raise FileNotFoundError(
            "未找到 JPC best_model。请附加数据集："
            "gongbaoxin/diconli-deberta-v3large-"
            "joint-paircons-bias-v1"
        )

    raise RuntimeError(
        "找到多个 JPC 候选模型：\n"
        + "\n".join(str(path) for path in unique_candidates)
    )


assert INPUT_PATH.is_file(), (
    f"输入文件不存在：{INPUT_PATH}\n"
    "可通过环境变量 DICO_INPUT_PATH 指定当前 phase 的 participant 文件。"
)

with INPUT_PATH.open(
    "r",
    encoding="utf-8",
    newline="",
) as handle:
    rows = list(csv.DictReader(handle))

required_columns = {"instance_id", "text1", "text2"}
missing_columns = required_columns - set(
    rows[0].keys() if rows else []
)
assert not missing_columns, (
    f"输入文件缺少列：{sorted(missing_columns)}"
)
assert rows, "输入文件为空。"

instance_ids = [str(row["instance_id"]) for row in rows]
assert len(instance_ids) == len(set(instance_ids)), (
    "输入文件存在重复 instance_id。"
)

MODEL_DIR = find_jpc_model()
print("Input:", INPUT_PATH)
print("Rows:", len(rows))
print("Model:", MODEL_DIR)

device = torch.device(
    "cuda:0" if torch.cuda.is_available() else "cpu"
)
print("Device:", device)

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_DIR),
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
    str(MODEL_DIR),
    local_files_only=True,
)

separator = tokenizer.sep_token or "[SEP]"
texts = [
    f"{str(row['text1']).strip()} {separator} "
    f"{str(row['text2']).strip()}"
    for row in rows
]

predicted_labels = []

with torch.inference_mode():
    for start in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[start:start + BATCH_SIZE]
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
        predictions = torch.argmax(logits, dim=-1).cpu().tolist()

        for index in predictions:
            predicted_labels.append(CLASS_NAMES[index])

        print(
            f"Progress: {min(start + BATCH_SIZE, len(texts))}/"
            f"{len(texts)}",
            flush=True,
        )

assert len(predicted_labels) == len(rows)
assert set(predicted_labels) <= set(CLASS_NAMES)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with OUTPUT_CSV.open(
    "w",
    encoding="utf-8",
    newline="",
) as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["instance_id", "label"],
        lineterminator="\n",
    )
    writer.writeheader()

    for row, label in zip(rows, predicted_labels):
        writer.writerow(
            {
                "instance_id": row["instance_id"],
                "label": label,
            }
        )

submission_metadata = {
    "model": "DeBERTa-v3-large JPC-BC",
    "checkpoint": "epoch 5",
    "pair_consistency_weight": 0.05,
    "negative_other_bias": 0.3,
    "input_path": str(INPUT_PATH),
    "input_rows": len(rows),
    "output_csv": str(OUTPUT_CSV),
    "label_counts": {
        label: predicted_labels.count(label)
        for label in CLASS_NAMES
    },
}

(OUTPUT_DIR / "submission_metadata.json").write_text(
    json.dumps(submission_metadata, indent=2) + "\n",
    encoding="utf-8",
)

print("\n========== Submission Ready ==========")
print("CSV:", OUTPUT_CSV)
print("Rows:", len(predicted_labels))
print("Predicted label counts:")
for label in CLASS_NAMES:
    print(f"  {label}: {predicted_labels.count(label)}")
