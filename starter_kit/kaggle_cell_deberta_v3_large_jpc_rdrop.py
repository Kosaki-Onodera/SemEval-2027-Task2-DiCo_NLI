import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


# Kaggle 运行参数
RUN_NAME = "deberta_v3_large_jpc_rdrop"
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
OUTPUT_ROOT = Path("/kaggle/working/dico_nli_runs") / f"{RUN_NAME}_{RUN_ID}"
TRAIN_OUTPUT = OUTPUT_ROOT / "train"
EXPORT_ROOT = Path("/kaggle/working") / f"{RUN_NAME}_export"

MODEL_PATH = os.environ.get("DICO_BASE_MODEL", "microsoft/deberta-v3-large")
DATA_ROOT = Path(
    os.environ.get(
        "DICO_DATA_ROOT",
        "/kaggle/input/datasets/gongbaoxin/dico-nli-dataset/final_data",
    )
)

SEED = 42
EPOCHS = 5
LEARNING_RATE = 2e-5
MICRO_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
MAX_LENGTH = 128
PAIR_CONSISTENCY_WEIGHT = 0.05
R_DROP_ALPHA = 0.05
LOG_EVERY_STEPS = 50

TRAIN_PATH = DATA_ROOT / "train/dico_nli_train_track1_participant_labeled.csv"
TRAIN_REFERENCE_PATH = DATA_ROOT / "train/dico_nli_train_track1_reference.csv"
DEV_PATH = DATA_ROOT / "dev/dico_nli_dev_track1_participant_labeled.csv"
DEV_REFERENCE_PATH = DATA_ROOT / "dev/dico_nli_dev_track1_reference.csv"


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
        raise RuntimeError(f"Command failed with exit code {return_code}")


def replace_once(text, old, new, description):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Patch target {description!r} occurred {count} times; expected once."
        )
    return text.replace(old, new)


for required_path in (
    TRAIN_PATH,
    TRAIN_REFERENCE_PATH,
    DEV_PATH,
    DEV_REFERENCE_PATH,
):
    assert required_path.is_file(), f"Missing required data file: {required_path}"

REPO_DIR = Path(
    tempfile.mkdtemp(prefix="dico_jpc_rdrop_repo_", dir="/kaggle/working")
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

starter_dir = REPO_DIR / "starter_kit"
main_file = starter_dir / "main.py"
trainer_file = starter_dir / "src/trainer/trainer.py"
model_file = starter_dir / "src/trainer/helpers/model.py"

main_source = main_file.read_text(encoding="utf-8")
main_source = replace_once(
    main_source,
    '    assert not (args.rdrop_alpha > 0 and args.pair_consistency_weight > 0), '
    '"Do not enable R-Drop and pair consistency together."\n',
    "",
    "remove R-Drop/pair-consistency exclusion",
)
main_file.write_text(main_source, encoding="utf-8")

trainer_source = trainer_file.read_text(encoding="utf-8")

old_output_block = '''                    outputs: SequenceClassifierOutput = self.model.forward(batch=batch, device=self.device)
                    if rdrop_alpha > 0:
                        second_outputs: SequenceClassifierOutput = self.model.forward(
                            batch=batch,
                            device=self.device,
                        )
                        ce_loss = 0.5 * (outputs.loss + second_outputs.loss)
                        kl_loss = self._symmetric_kl(
                            outputs.logits,
                            second_outputs.logits,
                        )
                        loss = ce_loss + rdrop_alpha * kl_loss
                    else:
                        loss = outputs.loss
'''

new_output_block = '''                    outputs: SequenceClassifierOutput = self.model.forward(
                        batch=batch,
                        device=self.device,
                    )
                    second_outputs = None
                    if rdrop_alpha > 0:
                        second_outputs = self.model.forward(
                            batch=batch,
                            device=self.device,
                        )
                        ce_loss = 0.5 * (outputs.loss + second_outputs.loss)
                        kl_loss = self._symmetric_kl(
                            outputs.logits,
                            second_outputs.logits,
                        )
                        loss = ce_loss + rdrop_alpha * kl_loss
                        epoch_rdrop_loss += kl_loss.item()
                    else:
                        ce_loss = outputs.loss
                        loss = ce_loss
                    epoch_ce_loss += ce_loss.item()
'''

trainer_source = replace_once(
    trainer_source,
    old_output_block,
    new_output_block,
    "R-Drop output block",
)

old_epoch_block = '''            epoch_loss = 0.0
            epoch_scl_loss = 0.0
'''

new_epoch_block = '''            epoch_loss = 0.0
            epoch_ce_loss = 0.0
            epoch_rdrop_loss = 0.0
            epoch_scl_loss = 0.0
'''

trainer_source = replace_once(
    trainer_source,
    old_epoch_block,
    new_epoch_block,
    "epoch loss accumulators",
)

old_pair_block = '''                    if pair_consistency_weight > 0 or negative_mass_penalty_weight > 0:
                        consistency_loss, negative_mass_loss = self._reversal_consistency_losses(
                            logits=outputs.logits,
                            pair_groups=batch["pair_groups"],
                        )
                        if consistency_loss is not None:
                            loss = loss + pair_consistency_weight * consistency_loss
                            epoch_consistency_loss += consistency_loss.item()
                            consistency_steps += 1
                        if negative_mass_loss is not None and negative_mass_penalty_weight > 0:
                            loss = loss + negative_mass_penalty_weight * negative_mass_loss
                            epoch_negative_mass_loss += negative_mass_loss.item()
                            negative_mass_steps += 1
'''

new_pair_block = '''                    if pair_consistency_weight > 0 or negative_mass_penalty_weight > 0:
                        consistency_loss, negative_mass_loss = self._reversal_consistency_losses(
                            logits=outputs.logits,
                            pair_groups=batch["pair_groups"],
                        )
                        if second_outputs is not None:
                            second_consistency_loss, second_negative_mass_loss = (
                                self._reversal_consistency_losses(
                                    logits=second_outputs.logits,
                                    pair_groups=batch["pair_groups"],
                                )
                            )
                            if consistency_loss is not None and second_consistency_loss is not None:
                                consistency_loss = 0.5 * (
                                    consistency_loss + second_consistency_loss
                                )
                            elif consistency_loss is None:
                                consistency_loss = second_consistency_loss
                            if (
                                negative_mass_loss is not None
                                and second_negative_mass_loss is not None
                            ):
                                negative_mass_loss = 0.5 * (
                                    negative_mass_loss + second_negative_mass_loss
                                )
                            elif negative_mass_loss is None:
                                negative_mass_loss = second_negative_mass_loss
                        if consistency_loss is not None:
                            loss = loss + pair_consistency_weight * consistency_loss
                            epoch_consistency_loss += consistency_loss.item()
                            consistency_steps += 1
                        if negative_mass_loss is not None and negative_mass_penalty_weight > 0:
                            loss = loss + negative_mass_penalty_weight * negative_mass_loss
                            epoch_negative_mass_loss += negative_mass_loss.item()
                            negative_mass_steps += 1
'''

trainer_source = replace_once(
    trainer_source,
    old_pair_block,
    new_pair_block,
    "pair consistency block",
)

old_log_block = '''            avg_loss = epoch_loss / train_data_len
            print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")
'''

new_log_block = '''            avg_loss = epoch_loss / train_data_len
            print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")
            print(
                f"Epoch {epoch + 1} average CE loss: "
                f"{epoch_ce_loss / train_data_len:.4f}"
            )
            if rdrop_alpha > 0:
                print(
                    f"Epoch {epoch + 1} average R-Drop symmetric KL: "
                    f"{epoch_rdrop_loss / train_data_len:.4f}"
                )
'''

trainer_source = replace_once(
    trainer_source,
    old_log_block,
    new_log_block,
    "epoch diagnostic logging",
)

trainer_file.write_text(trainer_source, encoding="utf-8")
print("代码补丁应用成功：CE + JSD pair consistency + R-Drop")


# =========================================================
# 修改 model.py：
# DeBERTa-v3-large 的 config 可能声明 FP16，但 AdamW + GradScaler
# 要求全参数训练的主权重和梯度保持 FP32。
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
            # gradients must stay FP32 even when autocast performs the forward
            # and backward computation in FP16. DeBERTa-v3-large declares FP16
            # in its stored config, which otherwise causes:
            # "Attempting to unscale FP16 gradients."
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
print("model.py 修改完成：全参数训练主权重固定为 FP32")

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
TRAIN_OUTPUT.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"
env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

print("\n训练配置：")
print(json.dumps({
    "model": MODEL_PATH,
    "seed": SEED,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "pair_consistency_weight": PAIR_CONSISTENCY_WEIGHT,
    "rdrop_alpha": R_DROP_ALPHA,
    "micro_batch_size": MICRO_BATCH_SIZE,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
}, indent=2))

train_command = [
    sys.executable,
    "-u",
    str(starter_dir / "main.py"),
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
    str(R_DROP_ALPHA),
    "--scl_weight",
    "0.0",
    "--pair_consistency_weight",
    str(PAIR_CONSISTENCY_WEIGHT),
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

checkpoint_root = TRAIN_OUTPUT / "checkpoints"
checkpoints = sorted(
    checkpoint_root.glob("epoch_*"),
    key=lambda path: int(path.name.split("_")[-1]),
)
assert checkpoints, f"No epoch checkpoints found under {checkpoint_root}"

bias_values = ",".join(f"{value / 10:.1f}" for value in range(-15, 11))
all_candidates = []
evaluation_root = OUTPUT_ROOT / "bias_evaluation"

for checkpoint in checkpoints:
    epoch_name = checkpoint.name
    evaluation_dir = evaluation_root / epoch_name
    run_stream(
        [
            sys.executable,
            "-u",
            str(starter_dir / "evaluate_bias_calibration.py"),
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
            "--selection_rule",
            "pareto_maximin",
        ],
        cwd=REPO_DIR,
        env=env,
    )
    rows = json.loads((evaluation_dir / "bias_results.json").read_text())
    for row in rows:
        row["epoch"] = int(epoch_name.split("_")[-1])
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
        min(row[name] for name in metric_names),
        row["hard_cons"],
        -abs(row["bias"]),
    ),
)

selection = {
    "selection_rule": "Pareto maximin; exported model uses best_balanced",
    "best_balanced": best_balanced,
    "best_f1_on_pareto_frontier": best_f1,
    "metric_definition": {
        "weighted_f1": "660 ordered dev instances",
        "soft_cons": "277 reversible source pairs",
        "hard_cons": "277 reversible source pairs",
    },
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

print("\nPareto candidates：")
for row in sorted(pareto, key=lambda item: item["weighted_f1"], reverse=True):
    print(
        f"epoch={row['epoch']} bias={row['bias']:+.1f} "
        f"F1={row['weighted_f1']:.6f} "
        f"Soft={row['soft_cons']:.6f} "
        f"Hard={row['hard_cons']:.6f} "
        f"N-F1={row['negative_f1']:.6f}"
    )

print("\nBalanced selection：", best_balanced)
print("F1 selection：", best_f1)

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

if EXPORT_ROOT.exists():
    shutil.rmtree(EXPORT_ROOT)
export_model_dir = EXPORT_ROOT / "best_model"
export_model_dir.mkdir(parents=True, exist_ok=True)

best_checkpoint = Path(best_balanced["checkpoint"])
config = AutoConfig.from_pretrained(str(best_checkpoint))
model = AutoModelForSequenceClassification.from_pretrained(
    str(best_checkpoint),
    config=config,
    torch_dtype=torch.float32,
)
negative_id = int(config.label2id["NEGATIVE_OTHER"])
with torch.no_grad():
    model.classifier.bias[negative_id] += float(best_balanced["bias"])
model.save_pretrained(str(export_model_dir))

tokenizer = AutoTokenizer.from_pretrained(str(best_checkpoint))
tokenizer.save_pretrained(str(export_model_dir))

training_config_path = TRAIN_OUTPUT / "training_config.json"
if training_config_path.is_file():
    shutil.copy2(
        training_config_path,
        export_model_dir / "training_config.json",
    )

(EXPORT_ROOT / "selection.json").write_text(
    json.dumps(selection, indent=2) + "\n",
    encoding="utf-8",
)

final_eval_dir = EXPORT_ROOT / "final_evaluation"
run_stream(
    [
        sys.executable,
        "-u",
        str(starter_dir / "evaluate_bias_calibration.py"),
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
        "--selection_rule",
        "pareto_maximin",
    ],
    cwd=REPO_DIR,
    env=env,
)

print("\n========== 最终结果 ==========")
print(
    f"epoch: {best_balanced['epoch']} | "
    f"bias: {best_balanced['bias']:+.1f}"
)
print(f"Weighted F1: {best_balanced['weighted_f1']:.12f}")
print(f"SoftCons:    {best_balanced['soft_cons']:.12f}")
print(f"HardCons:    {best_balanced['hard_cons']:.12f}")
print(
    f"NEGATIVE F1: {best_balanced['negative_f1']:.12f} | "
    f"precision={best_balanced['negative_precision']:.12f} | "
    f"recall={best_balanced['negative_recall']:.12f} | "
    f"predicted={best_balanced['negative_predicted']}"
)
print(f"\n权重目录：{export_model_dir}")
print(f"完整评测目录：{EXPORT_ROOT}")
