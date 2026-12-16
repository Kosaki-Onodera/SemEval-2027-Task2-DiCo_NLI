import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


# =========================================================
# Pair-loss attribution ablation
# CE and JPC differ only in pair_consistency_weight.
# Both use the same reversal-pair dataloader, seed and epoch.
# =========================================================
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
OUTPUT_ROOT = (
    Path("/kaggle/working/dico_nli_pairloss_ablation")
    / RUN_ID
)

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


for required_path in (
    TRAIN_PATH,
    TRAIN_REFERENCE_PATH,
    DEV_PATH,
    DEV_REFERENCE_PATH,
):
    assert required_path.is_file(), (
        f"Missing required data file: {required_path}"
    )

REPO_DIR = Path(
    tempfile.mkdtemp(
        prefix="dico_pairloss_ablation_repo_",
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

starter_dir = REPO_DIR / "starter_kit"
main_file = starter_dir / "main.py"
trainer_file = starter_dir / "src/trainer/trainer.py"
model_file = starter_dir / "src/trainer/helpers/model.py"


# =========================================================
# main.py:
# Add --force_paired_dataset so CE also uses the exact same
# reversal-pair grouped dataloader as JPC.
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


# =========================================================
# trainer.py:
# Build ReversalPairDataset when requested, independently
# of whether pair loss is enabled.
# =========================================================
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
# model.py:
# DeBERTa-v3-large requires FP32 master weights for
# full-parameter AdamW + GradScaler training.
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
print("CE 与 JPC 将使用完全相同的 reversal-pair dataloader")


OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["TOKENIZERS_PARALLELISM"] = "false"
env.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True",
)


def train_arm(name, pair_consistency_weight):
    run_dir = OUTPUT_ROOT / name
    eval_dir = OUTPUT_ROOT / f"{name}_eval_bias_0"
    run_dir.mkdir(parents=True, exist_ok=True)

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
        str(pair_consistency_weight),
        "--negative_mass_penalty_weight",
        "0.0",

        "--no-deterministic",
        "--results_dir",
        str(run_dir),
        "--reference_path",
        str(DEV_REFERENCE_PATH),
        "--save_path",
        str(run_dir),
        "--no-save_each_epoch",
    ]

    run_stream(
        train_command,
        cwd=REPO_DIR,
        env=env,
    )

    run_stream(
        [
            sys.executable,
            "-u",
            str(starter_dir / "evaluate_bias_calibration.py"),
            "--model_path",
            str(run_dir),
            "--dev_path",
            str(DEV_PATH),
            "--reference_path",
            str(DEV_REFERENCE_PATH),
            "--output_dir",
            str(eval_dir),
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

    row = json.loads(
        (eval_dir / "bias_results.json").read_text(
            encoding="utf-8"
        )
    )[0]

    return {
        "system": name,
        "checkpoint": "epoch 5",
        "bias": 0.0,
        "pair_consistency_weight": pair_consistency_weight,
        "weighted_f1": row["weighted_f1"],
        "soft_cons": row["soft_cons"],
        "hard_cons": row["hard_cons"],
        "accuracy": row["accuracy"],
        "negative_precision": row["negative_precision"],
        "negative_recall": row["negative_recall"],
        "negative_f1": row["negative_f1"],
        "negative_predicted": row["negative_predicted"],
        "model_dir": str(run_dir),
    }


print("\n========== 开始 CE 消融 ==========")
ce_result = train_arm(
    name="CE_pairgrouped_epoch5_bias0",
    pair_consistency_weight=0.0,
)

print("\n========== 开始 JPC 消融 ==========")
jpc_result = train_arm(
    name="JPC_pairgrouped_epoch5_bias0",
    pair_consistency_weight=0.05,
)

comparison = {
    "CE": ce_result,
    "JPC": jpc_result,
    "delta_JPC_minus_CE": {
        "weighted_f1": (
            jpc_result["weighted_f1"]
            - ce_result["weighted_f1"]
        ),
        "soft_cons": (
            jpc_result["soft_cons"]
            - ce_result["soft_cons"]
        ),
        "hard_cons": (
            jpc_result["hard_cons"]
            - ce_result["hard_cons"]
        ),
        "negative_f1": (
            jpc_result["negative_f1"]
            - ce_result["negative_f1"]
        ),
    },
}

(OUTPUT_ROOT / "pairloss_ablation.json").write_text(
    json.dumps(comparison, indent=2) + "\n",
    encoding="utf-8",
)

print("\n========== Pair Loss 归因结果 ==========")
print(
    "System | Checkpoint | Bias | Pair loss | "
    "Weighted F1 | SoftCons | HardCons | NEG F1"
)
for result in (ce_result, jpc_result):
    print(
        f"{result['system']} | epoch 5 | 0 | "
        f"{result['pair_consistency_weight']} | "
        f"{result['weighted_f1']:.6f} | "
        f"{result['soft_cons']:.6f} | "
        f"{result['hard_cons']:.6f} | "
        f"{result['negative_f1']:.6f}"
    )

print("\nJPC - CE:")
for metric, value in comparison["delta_JPC_minus_CE"].items():
    print(f"{metric}: {value:+.6f}")

print(f"\n结果目录：{OUTPUT_ROOT}")
