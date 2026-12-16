import gc
import json
import shutil
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


RUN_NAME = "dico_v3large_hinge_jpc_margin003"
BEST_DATASET_ROOT = Path("/kaggle/working") / f"{RUN_NAME}_best_dataset"

selection_paths = sorted(
    Path("/kaggle/working").glob(
        f"{RUN_NAME}/*/selection.json"
    ),
    key=lambda path: path.stat().st_mtime,
    reverse=True,
)
assert selection_paths, "No saved selection.json was found."

selection_path = selection_paths[0]
run_root = selection_path.parent
train_output = run_root / "train"
selection = json.loads(
    selection_path.read_text(encoding="utf-8")
)
best = selection["best_balanced"]
best_checkpoint = Path(best["checkpoint"])

assert best_checkpoint.is_dir(), (
    f"Best checkpoint is missing: {best_checkpoint}"
)

training_config_path = train_output / "training_config.json"
if training_config_path.is_file():
    training_config = json.loads(
        training_config_path.read_text(encoding="utf-8")
    )
    class_names = [
        str(label)
        for label in training_config["labels"]
    ]
else:
    class_names = [
        "BACKWARD_ENTAILMENT",
        "EQUIVALENCE",
        "FORWARD_ENTAILMENT",
        "NEGATIVE_OTHER",
    ]

negative_id = class_names.index("NEGATIVE_OTHER")
print("Selection:", selection_path)
print("Checkpoint:", best_checkpoint)
print("Label order:", class_names)
print("Selected bias:", best["bias"])

if BEST_DATASET_ROOT.exists():
    shutil.rmtree(BEST_DATASET_ROOT)
BEST_DATASET_ROOT.mkdir(parents=True, exist_ok=True)

export_model_dir = BEST_DATASET_ROOT / "best_model"
export_model_dir.mkdir(parents=True, exist_ok=True)

config = AutoConfig.from_pretrained(str(best_checkpoint))
model = AutoModelForSequenceClassification.from_pretrained(
    str(best_checkpoint),
    config=config,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
)

with torch.no_grad():
    model.classifier.bias[negative_id] += float(best["bias"])

model.save_pretrained(str(export_model_dir))

tokenizer = AutoTokenizer.from_pretrained(
    str(best_checkpoint),
    local_files_only=True,
)
tokenizer.save_pretrained(str(export_model_dir))

del model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\nSaved best model only:")
print(export_model_dir)
print("\nSelected metrics:")
print(f"Weighted F1: {best['weighted_f1']:.12f}")
print(f"SoftCons:    {best['soft_cons']:.12f}")
print(f"HardCons:    {best['hard_cons']:.12f}")
print(f"NEGATIVE F1: {best['negative_f1']:.12f}")
