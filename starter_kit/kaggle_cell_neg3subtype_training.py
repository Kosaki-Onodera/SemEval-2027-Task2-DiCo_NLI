import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path


# =========================================================
# DiCoNLI-NEG3Subtype-DeBERTaV3L
#
# Training objective:
#   official four-class CE
#   + 0.05 * margin-truncated pair consistency JSD
#   + 0.03 * NEGATIVE three-class subtype auxiliary CE
#
# The subtype head is training-only. Final inference uses the
# original four-class logits.
# =========================================================
RUN_NAME = "dico_v3large_hinge_jpc_neg3subtype"
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
OUTPUT_ROOT = Path("/kaggle/working") / RUN_NAME / RUN_ID
OUTPUT_DIR = OUTPUT_ROOT / "train"
BEST_DATASET_ROOT = Path("/kaggle/working") / f"{RUN_NAME}_best_dataset"

MODEL_PATH = os.environ.get(
    "DICO_BASE_MODEL",
    "microsoft/deberta-v3-large",
)
PAIR_CONSISTENCY_WEIGHT = 0.05
PAIR_CONSISTENCY_MARGIN = 0.03
NEGATIVE_SUBTYPE_WEIGHT = 0.03
SEED = 42
EPOCHS = 5
LEARNING_RATE = 2e-5
MICRO_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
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


def replace_once(text, old, new, description):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Patch target {description!r} occurred "
            f"{count} times; expected once."
        )
    return text.replace(old, new)


def find_unique_file(filename):
    package_root = os.environ.get("DICO_SUBTYPE_PACKAGE_ROOT")
    if package_root:
        package_path = Path(package_root)
        assert package_path.is_dir(), (
            f"DICO_SUBTYPE_PACKAGE_ROOT does not exist: "
            f"{package_path}"
        )
        candidates = list(package_path.rglob(filename))
    else:
        candidates = [
            path
            for root in (Path("/kaggle/input"), Path("/kaggle/working"))
            if root.is_dir()
            for path in root.rglob(filename)
        ]
    unique_candidates = list(dict.fromkeys(candidates))

    if len(unique_candidates) == 1:
        return unique_candidates[0]
    if not unique_candidates:
        raise FileNotFoundError(
            f"Cannot find required file: {filename}. Attach the "
            "negative_subtype_package_20261126 folder as a Kaggle Dataset."
        )
    raise RuntimeError(
        f"Multiple candidates found for {filename}:\n"
        + "\n".join(str(path) for path in unique_candidates)
    )


TRAIN_PATH = find_unique_file(
    "dico_nli_train_track1_participant_labeled_with_negative_subtype.csv"
)
SUBTYPE_REFERENCE_PATH = find_unique_file(
    "dico_nli_train_track1_reference_with_negative_subtype.csv"
)
DEV_PATH = find_unique_file(
    "dico_nli_dev_track1_participant_labeled_with_negative_subtype.csv"
)
DEV_REFERENCE_PATH = find_unique_file(
    "dico_nli_dev_track1_reference_with_negative_subtype.csv"
)

print("Resolved data files:")
print("  train:", TRAIN_PATH)
print("  train reference:", SUBTYPE_REFERENCE_PATH)
print("  dev:", DEV_PATH)
print("  dev reference:", DEV_REFERENCE_PATH)


# =========================================================
# Clone repository and apply training-only patches.
# =========================================================
REPO_DIR = Path(
    tempfile.mkdtemp(
        prefix="dico_neg3subtype_repo_",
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
main_file = STARTER_DIR / "main.py"
trainer_file = STARTER_DIR / "src/trainer/trainer.py"
model_file = STARTER_DIR / "src/trainer/helpers/model.py"


# =========================================================
# main.py:
# - force paired dataset
# - add subtype auxiliary loss weight
# =========================================================
main_source = main_file.read_text(encoding="utf-8")

main_source = replace_once(
    main_source,
    '    parser.add_argument("--train_reference_path", '
    'type=str, help="Reference CSV with reverse_pair_id, '
    'required for paired consistency training.")\n',
    '''    parser.add_argument("--train_reference_path", type=str, help="Reference CSV with reverse_pair_id, required for paired consistency training.")
    parser.add_argument(
        "--force_paired_dataset",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use reversal-pair grouped training data even when pair loss is disabled.",
    )
''',
    "force paired dataset argument",
)

main_source = replace_once(
    main_source,
    '    parser.add_argument("--pair_consistency_weight", '
    'type=float, default=0.0, help="Reversal-consistency '
    'KL weight for paired second-stage training.")\n',
    '''    parser.add_argument("--pair_consistency_weight", type=float, default=0.0, help="Reversal-consistency KL weight for paired second-stage training.")
    parser.add_argument(
        "--negative_subtype_weight",
        type=float,
        default=0.0,
        help="Training-only auxiliary CE weight for three NEGATIVE_OTHER subtypes.",
    )
    parser.add_argument(
        "--pair_consistency_margin",
        type=float,
        default=0.0,
        help="Only penalize pair JSD above this margin.",
    )
''',
    "negative subtype weight argument",
)

main_source = replace_once(
    main_source,
    '        "train_reference_path": args.train_reference_path,\n',
    '        "train_reference_path": args.train_reference_path,\n'
    '        "force_paired_dataset": args.force_paired_dataset,\n',
    "force paired dataset config",
)

main_source = replace_once(
    main_source,
    '        "pair_consistency_weight": args.pair_consistency_weight,\n',
    '        "pair_consistency_weight": args.pair_consistency_weight,\n'
    '        "pair_consistency_margin": args.pair_consistency_margin,\n'
    '        "negative_subtype_weight": args.negative_subtype_weight,\n',
    "negative subtype weight config",
)

main_file.write_text(main_source, encoding="utf-8")


# =========================================================
# trainer.py:
# - pair-grouped dataset support
# - training-only three-way subtype head
# =========================================================
trainer_source = trainer_file.read_text(encoding="utf-8")

trainer_source = replace_once(
    trainer_source,
    '''            pair_losses.append(
                0.5 * (first_to_midpoint + second_to_midpoint)
            )
''',
    '''            pair_jsd = 0.5 * (
                first_to_midpoint + second_to_midpoint
            )
            pair_margin = float(
                self.params.get("pair_consistency_margin", 0.0)
            )
            pair_losses.append(
                torch.relu(pair_jsd - pair_margin)
            )
''',
    "hinge pair JSD",
)

trainer_source = replace_once(
    trainer_source,
    "            if float(params.get(\"pair_consistency_weight\", 0.0)) > 0:\n"
    "                self.train_dataset = self._build_reversal_pair_dataset()\n",
    '''            if (
                float(params.get("pair_consistency_weight", 0.0)) > 0
                or bool(params.get("force_paired_dataset", False))
            ):
                self.train_dataset = self._build_reversal_pair_dataset()
''',
    "force paired dataset branch",
)

trainer_source = replace_once(
    trainer_source,
    "        pair_consistency_weight = float(\n"
    "            self.params.get(\"pair_consistency_weight\", 0.0)\n"
    "        )\n",
    '''        pair_consistency_weight = float(
            self.params.get("pair_consistency_weight", 0.0)
        )
        negative_subtype_weight = float(
            self.params.get("negative_subtype_weight", 0.0)
        )
''',
    "negative subtype weight",
)

trainer_source = replace_once(
    trainer_source,
    "        trainable_parameters = [\n"
    "            parameter\n"
    "            for parameter in self.model.parameters()\n"
    "            if parameter.requires_grad\n"
    "        ]\n",
    '''        self.negative_subtype_by_id = {}
        self.negative_subtype_head = None

        if negative_subtype_weight > 0:
            subtype_reference = pd.read_csv(
                str(self.params["train_reference_path"])
            )
            assert "negative_subtype_id" in subtype_reference.columns, (
                "The paired reference must contain negative_subtype_id."
            )

            for record in subtype_reference.to_dict(orient="records"):
                subtype_value = record.get("negative_subtype_id")
                if subtype_value is not None and not pd.isna(subtype_value):
                    self.negative_subtype_by_id[
                        str(record["instance_id"])
                    ] = int(subtype_value)

            self.negative_subtype_head = torch.nn.Linear(
                int(self.model.emb_size),
                3,
            ).to(self.device)

        trainable_parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        if self.negative_subtype_head is not None:
            trainable_parameters += list(
                self.negative_subtype_head.parameters()
            )
''',
    "negative subtype head parameters",
)

trainer_source = replace_once(
    trainer_source,
    "            epoch_loss = 0.0\n"
    "            epoch_scl_loss = 0.0\n",
    '''            epoch_loss = 0.0
            epoch_negative_subtype_loss = 0.0
            negative_subtype_steps = 0
            epoch_scl_loss = 0.0
''',
    "negative subtype loss accumulators",
)

trainer_source = replace_once(
    trainer_source,
    "                    else:\n"
    "                        loss = outputs.loss\n"
    "\n"
    "                    if scl_weight > 0:\n",
    '''                    else:
                        loss = outputs.loss

                    if (
                        negative_subtype_weight > 0
                        and self.negative_subtype_head is not None
                    ):
                        subtype_targets = torch.tensor(
                            [
                                self.negative_subtype_by_id.get(
                                    str(instance_id),
                                    -100,
                                )
                                for instance_id in batch["ids"]
                            ],
                            dtype=torch.long,
                            device=self.device,
                        )
                        subtype_mask = subtype_targets >= 0

                        if subtype_mask.any():
                            subtype_features = (
                                self.model.classifier_features()
                            )
                            subtype_logits = self.negative_subtype_head(
                                subtype_features[subtype_mask]
                            )
                            subtype_loss = F.cross_entropy(
                                subtype_logits,
                                subtype_targets[subtype_mask],
                            )
                            loss = (
                                loss
                                + negative_subtype_weight * subtype_loss
                            )
                            epoch_negative_subtype_loss += (
                                subtype_loss.item()
                            )
                            negative_subtype_steps += 1

                    if scl_weight > 0:
''',
    "negative subtype auxiliary loss",
)

trainer_source = replace_once(
    trainer_source,
    "            avg_loss = epoch_loss / train_data_len\n"
    "            print(f\"Epoch {epoch + 1} average loss: "
    "{avg_loss:.4f}\")\n",
    '''            avg_loss = epoch_loss / train_data_len
            print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")
            if (
                negative_subtype_weight > 0
                and negative_subtype_steps > 0
            ):
                print(
                    f"Epoch {epoch + 1} average NEGATIVE "
                    f"subtype loss: "
                    f"{epoch_negative_subtype_loss / negative_subtype_steps:.4f}"
                )
''',
    "negative subtype logging",
)

trainer_file.write_text(trainer_source, encoding="utf-8")


# =========================================================
# model.py: FP32 full-parameter master weights.
# =========================================================
model_source = model_file.read_text(encoding="utf-8")

old_model_block = '''        elif self.use_lora:
            # Keep trainable LoRA master weights in FP32 and use autocast in the
            # trainer. DeBERTa-v2-xxlarge is unstable when all weights are
            # converted directly to FP16.
            model_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForSequenceClassification.from_pretrained(**model_kwargs)
'''

new_model_block = '''        elif self.use_lora:
            # Keep trainable LoRA master weights in FP32 and use autocast in the
            # trainer. DeBERTa-v2-xxlarge is unstable when all weights are
            # converted directly to FP16.
            model_kwargs["torch_dtype"] = torch.float32
        else:
            model_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForSequenceClassification.from_pretrained(**model_kwargs)

        if not self.use_lora and not self.load_in_4bit:
            self.model.float()
            parameter_dtype = next(self.model.parameters()).dtype
            if parameter_dtype != torch.float32:
                raise RuntimeError(
                    "Full fine-tuning requires FP32 master weights, "
                    f"but received {parameter_dtype}."
                )
'''

model_source = replace_once(
    model_source,
    old_model_block,
    new_model_block,
    "FP32 full fine-tuning weights",
)

model_file.write_text(model_source, encoding="utf-8")

print("Runtime patches applied successfully.")
print("Subtype reference:", SUBTYPE_REFERENCE_PATH)


# =========================================================
# Train.
# =========================================================
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"
env.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True",
)

command = [
    sys.executable,
    "-u",
    str(STARTER_DIR / "main.py"),

    "--model_path",
    MODEL_PATH,
    "--tokenizer_path",
    MODEL_PATH,

    "--do_train",
    "--train_path",
    str(TRAIN_PATH),
    "--train_reference_path",
    str(SUBTYPE_REFERENCE_PATH),
    "--force_paired_dataset",

    "--do_dev",
    "--dev_path",
    str(DEV_PATH),
    "--no-do_test",

    "--seed",
    str(SEED),
    "--dropout",
    "0.1",
    "--warmup_pcrt",
    "0.05",
    "--lr",
    str(LEARNING_RATE),
    "--batch_size",
    str(MICRO_BATCH_SIZE),
    "--gradient_accumulation_steps",
    str(GRADIENT_ACCUMULATION_STEPS),
    "--wd",
    "1e-5",
    "--num_epochs",
    str(EPOCHS),

    "--no-is_optuna_trial",
    "--max_length",
    str(MAX_LENGTH),
    "--no-use_lora",
    "--gradient_checkpointing",
    "--use_amp",
    "--compute_dtype",
    "float16",

    "--negative_class_weight",
    "1.0",
    "--rdrop_alpha",
    "0.0",
    "--scl_weight",
    "0.0",
    "--pair_consistency_weight",
    str(PAIR_CONSISTENCY_WEIGHT),
    "--pair_consistency_margin",
    str(PAIR_CONSISTENCY_MARGIN),
    "--negative_mass_penalty_weight",
    "0.0",
    "--negative_subtype_weight",
    str(NEGATIVE_SUBTYPE_WEIGHT),

    "--no-deterministic",
    "--results_dir",
    str(OUTPUT_DIR),
    "--reference_path",
    str(DEV_REFERENCE_PATH),
    "--save_path",
    str(OUTPUT_DIR),
    "--save_each_epoch",
]

run_stream(command, cwd=REPO_DIR, env=env)

print("\n========== Training complete ==========")
print("Output directory:", OUTPUT_DIR)
print("Final model:", OUTPUT_DIR)
print(
    "Epoch checkpoints:",
    OUTPUT_DIR / "checkpoints",
)
print(
    "The NEGATIVE subtype head is training-only and is not used "
    "by final four-class inference."
)


# =========================================================
# In-process checkpoint evaluation.
# =========================================================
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


checkpoint_root = OUTPUT_DIR / "checkpoints"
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
    "model": MODEL_PATH,
    "seed": SEED,
    "epochs": EPOCHS,
    "pair_consistency_weight": PAIR_CONSISTENCY_WEIGHT,
    "pair_consistency_margin": PAIR_CONSISTENCY_MARGIN,
    "negative_subtype_weight": NEGATIVE_SUBTYPE_WEIGHT,
}
selection = {
    "selection_rule": (
        "Pareto maximin; exported model uses best_balanced"
    ),
    "best_balanced": best_balanced,
    "best_f1_on_pareto_frontier": best_f1,
    "configuration": config_payload,
}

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


# =========================================================
# Export only the selected best model.
# =========================================================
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

with torch.no_grad():
    model.classifier.bias[negative_index] += float(
        best_balanced["bias"]
    )

model.save_pretrained(str(export_model_dir))
tokenizer = AutoTokenizer.from_pretrained(
    str(best_checkpoint),
    local_files_only=True,
)
tokenizer.save_pretrained(str(export_model_dir))

best_export_config = {
    "selected_result": best_balanced,
    "best_f1_on_pareto_frontier": best_f1,
    "training": config_payload,
    "bias_embedded_in_classifier": True,
}
(OUTPUT_ROOT / "best_model_selection.json").write_text(
    json.dumps(best_export_config, indent=2) + "\n",
    encoding="utf-8",
)

del model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("\n========== Final selected model ==========")
print(
    f"epoch: {best_balanced['epoch']} | "
    f"bias: {best_balanced['bias']:+.1f}"
)
print(
    f"Weighted F1: {best_balanced['weighted_f1']:.12f}"
)
print(
    f"SoftCons: {best_balanced['soft_cons']:.12f}"
)
print(
    f"HardCons: {best_balanced['hard_cons']:.12f}"
)
print(f"\n模型目录：{export_model_dir}")
print(f"Dataset 目录：{BEST_DATASET_ROOT}")
