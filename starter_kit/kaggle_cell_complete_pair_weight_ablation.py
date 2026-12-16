import csv
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


# =========================================================
# Complete pair-weight ablation
#
# Existing:
#   lambda=0.00: seeds 42/43/44
#   lambda=0.02: seeds 42/43/44
#   lambda=0.05: seed 42
#   lambda=0.10: seed 42
#
# This cell trains the four missing runs:
#   lambda=0.05: seeds 43/44
#   lambda=0.10: seeds 43/44
#
# Fixed conditions:
#   DeBERTa-v3-large
#   full fine-tuning
#   epoch 5
#   bias 0
#   same reversal-pair grouped dataloader
#   R-Drop=0
#   SCL=0
# =========================================================
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
OUTPUT_ROOT = (
    Path("/kaggle/working/dico_complete_pair_weight_ablation")
    / RUN_ID
)

MISSING_GRID = {
    0.05: [43, 44],
    0.10: [43, 44],
}

MODEL_PATH = os.environ.get(
    "DICO_BASE_MODEL",
    "microsoft/deberta-v3-large",
)
DATA_ROOT = Path(
    os.environ.get(
        "DICO_DATA_ROOT",
        "/kaggle/input/datasets/gongbaoxin/dico-nli-dataset/final_data",
    )
)

TRAIN_PATH = (
    DATA_ROOT
    / "train/dico_nli_train_track1_participant_labeled.csv"
)
TRAIN_REFERENCE_PATH = (
    DATA_ROOT
    / "train/dico_nli_train_track1_reference.csv"
)
DEV_PATH = (
    DATA_ROOT
    / "dev/dico_nli_dev_track1_participant_labeled.csv"
)
DEV_REFERENCE_PATH = (
    DATA_ROOT
    / "dev/dico_nli_dev_track1_reference.csv"
)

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


for required_path in (
    TRAIN_PATH,
    TRAIN_REFERENCE_PATH,
    DEV_PATH,
    DEV_REFERENCE_PATH,
):
    assert required_path.is_file(), (
        f"Missing required data file: {required_path}"
    )


# =========================================================
# Clone repository.
# =========================================================
REPO_DIR = Path(
    tempfile.mkdtemp(
        prefix="dico_complete_ablation_repo_",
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
# Add --force_paired_dataset.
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
    '        "train_reference_path": args.train_reference_path,\n',
    '        "train_reference_path": args.train_reference_path,\n'
    '        "force_paired_dataset": args.force_paired_dataset,\n',
    "force paired dataset config",
)

main_file.write_text(main_source, encoding="utf-8")


trainer_source = trainer_file.read_text(encoding="utf-8")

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

trainer_file.write_text(trainer_source, encoding="utf-8")


# =========================================================
# DeBERTa-v3-large FP32 master weights.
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
            # Full fine-tuning uses AdamW and GradScaler. Master weights and
            # gradients must stay FP32 even when autocast performs forward and
            # backward computation in FP16.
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

print("代码补丁应用成功")
print("将训练四个缺失点：")
print("  lambda=0.05, seeds 43/44")
print("  lambda=0.10, seeds 43/44")


# =========================================================
# Evaluation imports.
# =========================================================
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from src.trainer.helpers.data_reader import label_encoder
from evaluation_functions import score_files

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

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"
env.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True",
)


def evaluate_bias_zero(model_dir, eval_dir):
    eval_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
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
    predicted_names = []

    with torch.inference_mode():
        for start in range(0, len(texts), 4):
            batch_texts = texts[start:start + 4]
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
            predictions = torch.argmax(
                logits,
                dim=-1,
            ).cpu().tolist()

            for index in predictions:
                predicted_names.append(class_names[index])

    prediction_path = eval_dir / "predictions_bias_0.csv"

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

    report = score_files(
        DEV_REFERENCE_PATH,
        prediction_path,
        output_dir=eval_dir,
        write_outputs=True,
    )
    payload = report.to_dict()
    negative = payload["classification"]["per_label"][
        "NEGATIVE_OTHER"
    ]

    return {
        "weighted_f1": payload["weighted_f1"],
        "soft_cons": payload["soft_cons"],
        "hard_cons": payload["hard_cons"],
        "accuracy": payload["classification"]["accuracy"],
        "negative_precision": negative["precision"],
        "negative_recall": negative["recall"],
        "negative_f1": negative["f1"],
        "negative_predicted": negative["predicted"],
        "model_dir": str(model_dir),
        "evaluation_dir": str(eval_dir),
    }


# =========================================================
# Train four missing runs.
# =========================================================
new_results = {
    "0.05": {},
    "0.10": {},
}

for pair_weight, seeds in MISSING_GRID.items():
    weight_tag = f"{pair_weight:.2f}"

    for seed in seeds:
        arm_root = (
            OUTPUT_ROOT
            / f"lambda_{weight_tag.replace('.', 'p')}"
            / f"seed_{seed}"
        )
        train_output = arm_root / "train"
        eval_output = arm_root / "evaluation_bias_0"
        train_output.mkdir(parents=True, exist_ok=True)

        print(
            f"\n========== Training lambda={weight_tag}, seed={seed} =========="
        )

        train_command = [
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
            str(TRAIN_REFERENCE_PATH),
            "--force_paired_dataset",

            "--do_dev",
            "--dev_path",
            str(DEV_PATH),
            "--no-do_test",

            "--seed",
            str(seed),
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
            str(pair_weight),
            "--negative_mass_penalty_weight",
            "0.0",

            "--no-deterministic",
            "--results_dir",
            str(train_output),
            "--reference_path",
            str(DEV_REFERENCE_PATH),
            "--save_path",
            str(train_output),
            "--no-save_each_epoch",
        ]

        run_stream(
            train_command,
            cwd=REPO_DIR,
            env=env,
        )

        print(
            f"\n========== Evaluating lambda={weight_tag}, seed={seed}, bias 0 =========="
        )
        result = evaluate_bias_zero(
            model_dir=train_output,
            eval_dir=eval_output,
        )
        result["seed"] = seed
        result["checkpoint"] = "epoch 5"
        result["bias"] = 0.0
        result["pair_consistency_weight"] = pair_weight
        new_results[weight_tag][str(seed)] = result


# =========================================================
# Complete 3-seed x 4-weight matrix.
# Existing values come from completed strict runs.
# =========================================================
complete_results = {
    "0.00": {
        "42": {
            "weighted_f1": 0.850925111356,
            "soft_cons": 0.859205776173,
            "hard_cons": 0.837545126354,
            "negative_f1": 0.687500000000,
            "negative_predicted": 118,
        },
        "43": {
            "weighted_f1": 0.839804576961,
            "soft_cons": 0.891696750903,
            "hard_cons": 0.844765342960,
            "negative_f1": 0.685714285714,
            "negative_predicted": 104,
        },
        "44": {
            "weighted_f1": 0.852151180733,
            "soft_cons": 0.862815884477,
            "hard_cons": 0.833935018051,
            "negative_f1": 0.697872340426,
            "negative_predicted": 129,
        },
    },
    "0.02": {
        "42": {
            "weighted_f1": 0.848479584810,
            "soft_cons": 0.891696750903,
            "hard_cons": 0.855595667870,
            "negative_f1": 0.676056338028,
            "negative_predicted": 107,
        },
        "43": {
            "weighted_f1": 0.829447482279,
            "soft_cons": 0.862815884477,
            "hard_cons": 0.823104693141,
            "negative_f1": 0.642533936652,
            "negative_predicted": 115,
        },
        "44": {
            "weighted_f1": 0.846785107742,
            "soft_cons": 0.880866425993,
            "hard_cons": 0.855595667870,
            "negative_f1": 0.648888888889,
            "negative_predicted": 119,
        },
    },
    "0.05": {
        "42": {
            "weighted_f1": 0.843567528675,
            "soft_cons": 0.902527075812,
            "hard_cons": 0.859205776173,
            "negative_f1": 0.654377880184,
            "negative_predicted": 111,
        },
        "43": new_results["0.05"]["43"],
        "44": new_results["0.05"]["44"],
    },
    "0.10": {
        "42": {
            "weighted_f1": 0.844617095989,
            "soft_cons": 0.891696750903,
            "hard_cons": 0.851985559567,
            "negative_f1": 0.669683257919,
            "negative_predicted": 115,
        },
        "43": new_results["0.10"]["43"],
        "44": new_results["0.10"]["44"],
    },
}


# =========================================================
# Means, sample SD, and paired deltas vs lambda=0.
# =========================================================
metric_names = [
    "weighted_f1",
    "soft_cons",
    "hard_cons",
    "negative_f1",
]
summaries = {}
paired_deltas = {}

for weight_tag in ["0.00", "0.02", "0.05", "0.10"]:
    summaries[weight_tag] = {}

    for metric in metric_names:
        values = [
            complete_results[weight_tag][seed][metric]
            for seed in ["42", "43", "44"]
        ]
        summaries[weight_tag][metric] = {
            "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values),
        }

    paired_deltas[weight_tag] = {}

    for seed in ["42", "43", "44"]:
        paired_deltas[weight_tag][seed] = {
            metric: (
                complete_results[weight_tag][seed][metric]
                - complete_results["0.00"][seed][metric]
            )
            for metric in metric_names
        }

payload = {
    "conditions": {
        "model": MODEL_PATH,
        "epoch": 5,
        "bias": 0.0,
        "r_drop": 0.0,
        "scl": 0.0,
        "same_pair_grouped_dataloader": True,
    },
    "complete_results": complete_results,
    "three_seed_summary": summaries,
    "paired_deltas_vs_lambda_0": paired_deltas,
}

(OUTPUT_ROOT / "complete_pair_weight_ablation.json").write_text(
    json.dumps(payload, indent=2) + "\n",
    encoding="utf-8",
)


# =========================================================
# Final output.
# =========================================================
print("\n========== Complete Pair Weight Ablation ==========")
print(
    "Lambda | Seed | Weighted F1 | SoftCons | HardCons | "
    "NEG F1 | N predicted"
)

for weight_tag in ["0.00", "0.02", "0.05", "0.10"]:
    for seed in ["42", "43", "44"]:
        row = complete_results[weight_tag][seed]
        print(
            f"{weight_tag} | {seed} | "
            f"{row['weighted_f1']:.12f} | "
            f"{row['soft_cons']:.12f} | "
            f"{row['hard_cons']:.12f} | "
            f"{row['negative_f1']:.12f} | "
            f"{row['negative_predicted']}"
        )

print("\n========== Three-seed Mean ± Sample SD ==========")
for weight_tag in ["0.00", "0.02", "0.05", "0.10"]:
    print(f"\nlambda={weight_tag}")
    for metric in metric_names:
        row = summaries[weight_tag][metric]
        print(
            f"{metric}: {row['mean']:.12f} "
            f"± {row['sample_std']:.12f}"
        )

print("\n========== Paired Delta vs Lambda=0 ==========")
print(
    "Lambda | Seed | Delta F1 | Delta SoftCons | "
    "Delta HardCons | Delta NEG F1"
)

for weight_tag in ["0.02", "0.05", "0.10"]:
    for seed in ["42", "43", "44"]:
        row = paired_deltas[weight_tag][seed]
        print(
            f"{weight_tag} | {seed} | "
            f"{row['weighted_f1']:+.12f} | "
            f"{row['soft_cons']:+.12f} | "
            f"{row['hard_cons']:+.12f} | "
            f"{row['negative_f1']:+.12f}"
        )

print(f"\n结果目录：{OUTPUT_ROOT}")
