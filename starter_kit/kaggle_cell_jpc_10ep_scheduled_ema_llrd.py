import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


# =========================================================
# DiCo-NLI
# DeBERTa-v3-large
# CE + reversal-pair JSD
#
# seed 42
# 10 epochs
# pair weight:
#   epoch 1-2: 0
#   epoch 3-5: linear 0 -> 0.02
#   epoch 6-10: cosine 0.02 -> 0.005
#
# cosine LR schedule
# layer-wise LR decay = 0.9
# EMA decay = 0.995
# =========================================================

RUN_NAME = "dico_v3large_jpc_10ep_scheduled_ema_llrd"
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
OUTPUT_ROOT = Path("/kaggle/working") / RUN_NAME / RUN_ID
TRAIN_OUTPUT = OUTPUT_ROOT / "train"
BEST_DATASET_ROOT = Path("/kaggle/working") / f"{RUN_NAME}_best_dataset"
EXPORT_ROOT = BEST_DATASET_ROOT

MODEL_PATH = os.environ.get(
    "DICO_BASE_MODEL",
    "microsoft/deberta-v3-large",
)


def resolve_data_file(filename):
    preferred_root_text = os.environ.get("DICO_DATA_ROOT")
    preferred_roots = []

    if preferred_root_text:
        preferred_root = Path(preferred_root_text)
        preferred_roots.extend(
            [
                preferred_root / "train" / filename,
                preferred_root / "dev" / filename,
                preferred_root / filename,
            ]
        )

    for candidate in preferred_roots:
        if candidate.is_file():
            return candidate

    search_roots = [
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ]
    for search_root in search_roots:
        if not search_root.is_dir():
            continue
        for candidate in search_root.rglob(filename):
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"Could not find {filename!r} under /kaggle/input "
        "or /kaggle/working. Attach the DiCo-NLI data dataset."
    )


TRAIN_PATH = resolve_data_file(
    "dico_nli_train_track1_participant_labeled.csv"
)
TRAIN_REFERENCE_PATH = resolve_data_file(
    "dico_nli_train_track1_reference.csv"
)
DEV_PATH = resolve_data_file(
    "dico_nli_dev_track1_participant_labeled.csv"
)
DEV_REFERENCE_PATH = resolve_data_file(
    "dico_nli_dev_track1_reference.csv"
)

SEED = 42
EPOCHS = 10
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 1e-5
WARMUP_PERCENT = 0.10
MICRO_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
MAX_LENGTH = 128

PAIR_WEIGHT_MAX = 0.02
PAIR_WEIGHT_FINAL = 0.005
PAIR_WARMUP_EPOCHS = 2
PAIR_RAMP_EPOCHS = 3
LLRD_DECAY = 0.9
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


def replace_once(text, old, new, description):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Patch target {description!r} occurred {count} times; "
            "expected once."
        )
    return text.replace(old, new)


required_paths = (
    TRAIN_PATH,
    TRAIN_REFERENCE_PATH,
    DEV_PATH,
    DEV_REFERENCE_PATH,
)

for required_path in required_paths:
    assert required_path.is_file(), (
        f"Missing required data file: {required_path}"
    )
    print(f"Resolved data file: {required_path}")


# =========================================================
# Clone repository.
# =========================================================
REPO_DIR = Path(
    tempfile.mkdtemp(
        prefix="dico_jpc_10ep_repo_",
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
trainer_file = STARTER_DIR / "src/trainer/trainer.py"
model_file = STARTER_DIR / "src/trainer/helpers/model.py"


# =========================================================
# Keep full fine-tuning master weights in FP32.
# Newer repository revisions may already contain this patch.
# =========================================================
model_source = model_file.read_text(encoding="utf-8")

if "Full fine-tuning parameter dtype: float32" not in model_source:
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
            # AdamW and GradScaler require FP32 master weights.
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
            print("Full fine-tuning parameter dtype: float32")
'''

    model_source = replace_once(
        model_source,
        old_model_block,
        new_model_block,
        "FP32 full fine-tuning weights",
    )
    model_file.write_text(model_source, encoding="utf-8")


# =========================================================
# Patch trainer:
#   1. defaults for schedule, LLRD and EMA
#   2. cosine LR schedule
#   3. LLRD optimizer parameter groups
#   4. scheduled pair consistency weight
#   5. EMA checkpoint saving
# =========================================================
trainer_source = trainer_file.read_text(encoding="utf-8")

trainer_source = replace_once(
    trainer_source,
    '''        self.params.setdefault("gradient_accumulation_steps", 1)
        self.params.setdefault("deterministic", True)
''',
    '''        self.params.setdefault("gradient_accumulation_steps", 1)
        self.params.setdefault("deterministic", True)
        self.params.setdefault("llrd_decay", 0.9)
        self.params.setdefault("ema_decay", 0.995)
        self.params.setdefault("pair_warmup_epochs", 2)
        self.params.setdefault("pair_ramp_epochs", 3)
        self.params.setdefault("pair_weight_final", 0.005)
''',
    "trainer defaults",
)

old_optimizer_block = '''        trainable_parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError("No trainable parameters were found.")

        optimizer = torch.optim.AdamW(
            params=trainable_parameters,
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-6,
        )
'''

new_optimizer_block = '''        named_trainable_parameters = [
            (name, parameter)
            for name, parameter in self.model.model.named_parameters()
            if parameter.requires_grad
        ]
        trainable_parameters = [
            parameter
            for _, parameter in named_trainable_parameters
        ]
        named_trainable_by_name = dict(named_trainable_parameters)
        if not trainable_parameters:
            raise RuntimeError("No trainable parameters were found.")

        llrd_decay = float(self.params.get("llrd_decay", 0.9))
        if not 0.0 < llrd_decay <= 1.0:
            raise ValueError("llrd_decay must be in (0, 1].")

        layer_numbers = []
        for parameter_name, _ in named_trainable_parameters:
            match = re.search(r"encoder\\.layer\\.(\\d+)\\.", parameter_name)
            if match is not None:
                layer_numbers.append(int(match.group(1)))
        num_layers = max(layer_numbers) + 1 if layer_numbers else 0

        parameter_groups = {}
        for parameter_name, parameter in named_trainable_parameters:
            match = re.search(r"encoder\\.layer\\.(\\d+)\\.", parameter_name)
            if match is not None:
                layer_index = int(match.group(1))
                group_index = num_layers - layer_index
            elif (
                "embeddings" in parameter_name
                or "rel_embeddings" in parameter_name
            ):
                group_index = num_layers + 1
            else:
                group_index = 0

            no_decay = any(
                token in parameter_name.lower()
                for token in ("bias", "layernorm", "layer_norm")
            )
            group_key = (group_index, no_decay)
            if group_key not in parameter_groups:
                parameter_groups[group_key] = {
                    "params": [],
                    "lr": lr * (llrd_decay ** group_index),
                    "weight_decay": 0.0 if no_decay else weight_decay,
                }
            parameter_groups[group_key]["params"].append(parameter)

        optimizer_parameter_groups = list(parameter_groups.values())
        optimizer = torch.optim.AdamW(
            params=optimizer_parameter_groups,
            betas=(0.9, 0.999),
            eps=1e-6,
        )
'''

trainer_source = replace_once(
    trainer_source,
    old_optimizer_block,
    new_optimizer_block,
    "LLRD optimizer parameter groups",
)

trainer_source = replace_once(
    trainer_source,
    '''        scheduler = transformers.get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_training_steps,
        )
''',
    '''        scheduler = transformers.get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_training_steps,
        )
''',
    "cosine LR scheduler",
)

trainer_source = replace_once(
    trainer_source,
    '''        print(f"Pair consistency weight: {pair_consistency_weight}")
        print(f"NEGATIVE mass penalty weight: {negative_mass_penalty_weight}")
''',
    '''        print(f"Pair consistency maximum weight: {pair_consistency_weight}")
        print(
            "Pair consistency schedule: "
            f"warmup={int(self.params.get('pair_warmup_epochs', 2))} epochs, "
            f"ramp={int(self.params.get('pair_ramp_epochs', 3))} epochs, "
            f"final={float(self.params.get('pair_weight_final', 0.005))}"
        )
        print(f"Layer-wise LR decay: {llrd_decay}")
        print(f"EMA decay: {float(self.params.get('ema_decay', 0.0))}")
        print(f"NEGATIVE mass penalty weight: {negative_mass_penalty_weight}")
''',
    "training schedule logging",
)

old_epoch_start = '''        for epoch in range(num_epochs):
            print(f"\\n>>> Epoch {epoch + 1}/{num_epochs}")
            if scl_weight > 0:
'''

new_epoch_start = '''        ema_decay = float(self.params.get("ema_decay", 0.0))
        ema_state = {}
        if ema_decay > 0:
            for parameter_name, parameter in self.model.model.named_parameters():
                if parameter.requires_grad:
                    ema_state[parameter_name] = (
                        parameter.detach()
                        .to(dtype=torch.float16)
                        .clone()
                    )
            print(
                "EMA initialized in FP16 for "
                f"{len(ema_state)} trainable tensors."
            )

        def save_with_ema(path):
            if not ema_state:
                self.model.save(path=str(path))
                return

            named_parameters = list(self.model.model.named_parameters())
            raw_data = {}
            try:
                for parameter_name, parameter in named_parameters:
                    if parameter_name not in ema_state:
                        continue
                    raw_data[parameter_name] = parameter.data
                    parameter.data = ema_state[parameter_name]

                self.model.save(path=str(path))
            finally:
                for parameter_name, parameter in named_parameters:
                    if parameter_name in raw_data:
                        parameter.data = raw_data[parameter_name]

        pair_warmup_epochs = int(
            self.params.get("pair_warmup_epochs", 2)
        )
        pair_ramp_epochs = int(
            self.params.get("pair_ramp_epochs", 3)
        )
        pair_weight_final = float(
            self.params.get("pair_weight_final", 0.005)
        )

        for epoch in range(num_epochs):
            print(f"\\n>>> Epoch {epoch + 1}/{num_epochs}")

            if pair_consistency_weight <= 0:
                scheduled_pair_consistency_weight = 0.0
            elif epoch < pair_warmup_epochs:
                scheduled_pair_consistency_weight = 0.0
            elif epoch < pair_warmup_epochs + pair_ramp_epochs:
                ramp_step = epoch - pair_warmup_epochs + 1
                scheduled_pair_consistency_weight = (
                    pair_consistency_weight
                    * ramp_step
                    / max(pair_ramp_epochs, 1)
                )
            else:
                decay_start = pair_warmup_epochs + pair_ramp_epochs
                decay_span = num_epochs - decay_start
                if decay_span <= 1:
                    decay_progress = 1.0
                else:
                    decay_progress = (
                        epoch - decay_start
                    ) / (decay_span - 1)
                decay_progress = min(max(decay_progress, 0.0), 1.0)
                scheduled_pair_consistency_weight = (
                    pair_weight_final
                    + (pair_consistency_weight - pair_weight_final)
                    * 0.5
                    * (1.0 + math.cos(math.pi * decay_progress))
                )

            print(
                "Effective pair consistency weight: "
                f"{scheduled_pair_consistency_weight:.6f}"
            )

            if scl_weight > 0:
'''

trainer_source = replace_once(
    trainer_source,
    old_epoch_start,
    new_epoch_start,
    "EMA and pair schedule setup",
)

trainer_source = replace_once(
    trainer_source,
    '''                    if pair_consistency_weight > 0 or negative_mass_penalty_weight > 0:
''',
    '''                    if scheduled_pair_consistency_weight > 0 or negative_mass_penalty_weight > 0:
''',
    "scheduled pair consistency condition",
)

trainer_source = replace_once(
    trainer_source,
    '''                            loss = loss + pair_consistency_weight * consistency_loss
''',
    '''                            loss = loss + scheduled_pair_consistency_weight * consistency_loss
''',
    "scheduled pair consistency loss",
)

trainer_source = replace_once(
    trainer_source,
    '''                    self.scaler.step(optimizer)
                    self.scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
''',
    '''                    self.scaler.step(optimizer)
                    self.scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    if ema_state:
                        with torch.no_grad():
                            for ema_name, ema_tensor in ema_state.items():
                                parameter = named_trainable_by_name.get(
                                    ema_name
                                )
                                if parameter is None:
                                    continue
                                ema_tensor.mul_(ema_decay).add_(
                                    parameter.detach().to(dtype=ema_tensor.dtype),
                                    alpha=1.0 - ema_decay,
                                )
''',
    "EMA update after optimizer step",
)

trainer_source = replace_once(
    trainer_source,
    '''                print(f"Saving {checkpoint_kind} for epoch {epoch + 1} to: {checkpoint_path}")
                self.model.save(path=str(checkpoint_path))
''',
    '''                print(f"Saving {checkpoint_kind} for epoch {epoch + 1} to: {checkpoint_path}")
                save_with_ema(checkpoint_path)
''',
    "EMA epoch checkpoint save",
)

trainer_source = replace_once(
    trainer_source,
    '''            print(f"Saving model in path: {self.params['save_path']}")
            self.model.save(path=str(self.params["save_path"]))
''',
    '''            print(f"Saving model in path: {self.params['save_path']}")
            save_with_ema(self.params["save_path"])
''',
    "EMA final model save",
)

trainer_source = replace_once(
    trainer_source,
    '''            if pair_consistency_weight > 0 and consistency_steps > 0:
                print(
                    f"Epoch {epoch + 1} average reversal consistency loss: "
                    f"{epoch_consistency_loss / consistency_steps:.4f}"
                )
''',
    '''            if scheduled_pair_consistency_weight > 0 and consistency_steps > 0:
                print(
                    f"Epoch {epoch + 1} average reversal consistency loss: "
                    f"{epoch_consistency_loss / consistency_steps:.4f}"
                )
                print(
                    f"Epoch {epoch + 1} effective pair weight: "
                    f"{scheduled_pair_consistency_weight:.6f}"
                )
''',
    "epoch pair loss logging",
)

trainer_file.write_text(trainer_source, encoding="utf-8")
print("trainer.py 修改完成")


# =========================================================
# Run training.
# =========================================================
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
TRAIN_OUTPUT.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"
env.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True",
)

config_payload = {
    "model": MODEL_PATH,
    "seed": SEED,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "warmup_percent": WARMUP_PERCENT,
    "micro_batch_size": MICRO_BATCH_SIZE,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
    "pair_consistency_weight_max": PAIR_WEIGHT_MAX,
    "pair_consistency_weight_final": PAIR_WEIGHT_FINAL,
    "pair_warmup_epochs": PAIR_WARMUP_EPOCHS,
    "pair_ramp_epochs": PAIR_RAMP_EPOCHS,
    "llrd_decay": LLRD_DECAY,
    "ema_decay": EMA_DECAY,
}

print("\n训练配置：")
print(json.dumps(config_payload, indent=2))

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

    "--do_dev",
    "--dev_path",
    str(DEV_PATH),
    "--no-do_test",

    "--seed",
    str(SEED),
    "--dropout",
    "0.1",
    "--warmup_pcrt",
    str(WARMUP_PERCENT),
    "--lr",
    str(LEARNING_RATE),
    "--batch_size",
    str(MICRO_BATCH_SIZE),
    "--gradient_accumulation_steps",
    str(GRADIENT_ACCUMULATION_STEPS),
    "--wd",
    str(WEIGHT_DECAY),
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
    str(PAIR_WEIGHT_MAX),
    "--negative_mass_penalty_weight",
    "0.0",
    "--no-deterministic",

    "--results_dir",
    str(TRAIN_OUTPUT),
    "--reference_path",
    str(DEV_REFERENCE_PATH),
    "--save_path",
    str(TRAIN_OUTPUT),
    "--save_each_epoch",
]

run_stream(train_command, cwd=REPO_DIR, env=env)


# =========================================================
# Evaluate every EMA checkpoint and run bias calibration.
# =========================================================
checkpoint_root = TRAIN_OUTPUT / "checkpoints"
checkpoints = sorted(
    checkpoint_root.glob("epoch_*"),
    key=lambda path: int(path.name.split("_")[-1]),
)
assert checkpoints, f"No checkpoints found under {checkpoint_root}"

bias_values = ",".join(
    f"{step / 10:.1f}"
    for step in range(-15, 11)
)
all_candidates = []
evaluation_root = OUTPUT_ROOT / "checkpoint_bias_evaluation"

for checkpoint in checkpoints:
    epoch_number = int(checkpoint.name.split("_")[-1])
    evaluation_dir = evaluation_root / checkpoint.name

    print(
        f"\n========== Evaluating checkpoint epoch "
        f"{epoch_number}/{EPOCHS} =========="
    )

    run_stream(
        [
            sys.executable,
            "-u",
            str(STARTER_DIR / "evaluate_bias_calibration.py"),
            "--model_path",
            str(checkpoint),
            "--dev_path",
            str(DEV_PATH),
            "--reference_path",
            str(DEV_REFERENCE_PATH),
            "--output_dir",
            str(evaluation_dir),
            "--max_length",
            str(MAX_LENGTH),
            "--compute_dtype",
            "float16",
            "--biases",
            bias_values,
        ],
        cwd=REPO_DIR,
        env=env,
    )

    rows = json.loads(
        (evaluation_dir / "bias_results.json").read_text(
            encoding="utf-8"
        )
    )
    for row in rows:
        row["epoch"] = epoch_number
        row["checkpoint"] = str(checkpoint)
        all_candidates.append(row)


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
# Export one final single model with the selected bias embedded.
# =========================================================
import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

if EXPORT_ROOT.exists():
    shutil.rmtree(EXPORT_ROOT)
EXPORT_ROOT.mkdir(parents=True, exist_ok=True)

best_checkpoint = Path(best_balanced["checkpoint"])
export_model_dir = EXPORT_ROOT / "best_model"
export_model_dir.mkdir(parents=True, exist_ok=True)

config = AutoConfig.from_pretrained(str(best_checkpoint))
model = AutoModelForSequenceClassification.from_pretrained(
    str(best_checkpoint),
    config=config,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
)

negative_id = int(config.label2id["NEGATIVE_OTHER"])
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
(export_model_dir / "selection.json").write_text(
    json.dumps(export_config, indent=2) + "\n",
    encoding="utf-8",
)

final_eval_dir = EXPORT_ROOT / "final_evaluation"
run_stream(
    [
        sys.executable,
        "-u",
        str(STARTER_DIR / "evaluate_bias_calibration.py"),
        "--model_path",
        str(export_model_dir),
        "--dev_path",
        str(DEV_PATH),
        "--reference_path",
        str(DEV_REFERENCE_PATH),
        "--output_dir",
        str(final_eval_dir),
        "--max_length",
        str(MAX_LENGTH),
        "--compute_dtype",
        "float16",
        "--biases",
        "0.0",
    ],
    cwd=REPO_DIR,
    env=env,
)

dataset_manifest = {
    "dataset_root": str(BEST_DATASET_ROOT),
    "model_directory": str(export_model_dir),
    "selected_epoch": best_balanced["epoch"],
    "selected_bias": best_balanced["bias"],
    "bias_embedded_in_classifier": True,
    "weighted_f1": best_balanced["weighted_f1"],
    "soft_cons": best_balanced["soft_cons"],
    "hard_cons": best_balanced["hard_cons"],
    "negative_f1": best_balanced["negative_f1"],
    "selection_rule": (
        "Pareto frontier, then maximize the worst official metric"
    ),
    "training_configuration": config_payload,
}

(BEST_DATASET_ROOT / "dataset_manifest.json").write_text(
    json.dumps(dataset_manifest, indent=2) + "\n",
    encoding="utf-8",
)

(BEST_DATASET_ROOT / "README.txt").write_text(
    "\n".join(
        [
            "DiCo-NLI best single model",
            "",
            "Load the model from: best_model/",
            "The selected NEGATIVE_OTHER bias is already embedded",
            "in the classifier. Do not add it again during inference.",
            "",
            f"Selected epoch: {best_balanced['epoch']}",
            f"Selected bias: {best_balanced['bias']:+.1f}",
            f"Weighted F1: {best_balanced['weighted_f1']:.12f}",
            f"SoftCons: {best_balanced['soft_cons']:.12f}",
            f"HardCons: {best_balanced['hard_cons']:.12f}",
            f"NEGATIVE F1: {best_balanced['negative_f1']:.12f}",
            "",
        ]
    ),
    encoding="utf-8",
)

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
print(
    f"NEGATIVE F1: "
    f"{best_balanced['negative_f1']:.12f} | "
    f"precision={best_balanced['negative_precision']:.12f} | "
    f"recall={best_balanced['negative_recall']:.12f} | "
    f"predicted={best_balanced['negative_predicted']}"
)
print(f"\n模型目录：{export_model_dir}")
print(f"用于创建 Kaggle Dataset 的目录：{BEST_DATASET_ROOT}")
print(f"结果目录：{OUTPUT_ROOT}")
