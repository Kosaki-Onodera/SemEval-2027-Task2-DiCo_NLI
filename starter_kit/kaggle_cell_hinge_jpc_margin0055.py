import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import pandas as pd


# =========================================================
# DiCo-NLI Hinge-JPC margin 0.055
#
# CE + margin-truncated reversal-pair JSD:
#   L_main = CE + 0.05 * mean(relu(JSD - 0.055))
#   PiC auxiliary branch is disabled.
#
# DeBERTa-v3-large
# full fine-tuning
# seed 42
# 5 epochs
# pair weight 0.05
# pair margin 0.055
# R-Drop 0, SCL 0
# =========================================================

RUN_NAME = "dico_v3large_hinge_jpc_margin0055"
RUN_ID = time.strftime("%Y%m%d_%H%M%S")
OUTPUT_ROOT = Path("/kaggle/working") / RUN_NAME / RUN_ID
TRAIN_OUTPUT = OUTPUT_ROOT / "train"
BEST_DATASET_ROOT = Path("/kaggle/working") / f"{RUN_NAME}_best_dataset"

MODEL_PATH = os.environ.get(
    "DICO_BASE_MODEL",
    "microsoft/deberta-v3-large",
)


def resolve_data_file(filename):
    preferred_root_text = os.environ.get("DICO_DATA_ROOT")
    if preferred_root_text:
        preferred_root = Path(preferred_root_text)
        for candidate in (
            preferred_root / "train" / filename,
            preferred_root / "dev" / filename,
            preferred_root / filename,
        ):
            if candidate.is_file():
                return candidate

    for search_root in (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    ):
        if not search_root.is_dir():
            continue
        for candidate in search_root.rglob(filename):
            if candidate.is_file():
                return candidate

    raise FileNotFoundError(
        f"Could not find {filename!r}. Attach the DiCo-NLI data dataset."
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
EPOCHS = 5
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 1e-5
WARMUP_PERCENT = 0.05
MICRO_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 16
MAX_LENGTH = 128
PAIR_CONSISTENCY_WEIGHT = 0.05
PAIR_CONSISTENCY_MARGIN = 0.055
PIC_ENABLED = False
PIC_AUX_WEIGHT = 0.0
PIC_BATCH_EVERY = 4
PIC_MAX_PER_CLASS = 600


def normalize_text(value):
    text = str(value)
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def truncate_context(value, max_words=40):
    words = normalize_text(value).split()
    return " ".join(words[:max_words])


def find_local_pic_train():
    search_roots = (
        Path("/kaggle/input"),
        Path("/kaggle/working"),
    )

    for root in search_roots:
        if not root.is_dir():
            continue

        for path in root.rglob("*.csv"):
            lowered = path.name.lower()
            if "clean" in lowered:
                continue
            if "pic" not in lowered and "phrase_similarity" not in lowered:
                continue
            try:
                frame = pd.read_csv(path)
            except Exception:
                continue
            if {
                "phrase1",
                "phrase2",
                "sentence1",
                "sentence2",
                "label",
            }.issubset(frame.columns):
                return frame

        for path in root.rglob("*.json"):
            if "train-hard" not in path.name.lower():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                return pd.DataFrame(payload["data"])

    return None


def load_pic_train_frame():
    local_frame = find_local_pic_train()
    if local_frame is not None:
        print("Loaded PiC train data from a local Kaggle file.")
        return local_frame

    try:
        from datasets import load_dataset
    except ImportError:
        run_stream(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "datasets",
            ]
        )
        from datasets import load_dataset

    hf_token = os.environ.get("HF_TOKEN")
    dataset = load_dataset(
        "PiC/phrase_similarity",
        "PS-hard",
        split="train",
        token=hf_token,
    )
    return dataset.to_pandas()


def label_to_binary(value):
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"positive", "similar", "1", "true"}:
            return 1
        if lowered in {"negative", "not_similar", "0", "false"}:
            return 0
    return int(value)


def prepare_pic_data():
    frame = load_pic_train_frame().copy()
    required_columns = {
        "phrase1",
        "phrase2",
        "sentence1",
        "sentence2",
        "label",
    }
    missing = required_columns - set(frame.columns)
    assert not missing, (
        f"PiC train data is missing columns: {sorted(missing)}"
    )

    frame["phrase1"] = frame["phrase1"].map(normalize_text)
    frame["phrase2"] = frame["phrase2"].map(normalize_text)
    frame["sentence1"] = frame["sentence1"].map(normalize_text)
    frame["sentence2"] = frame["sentence2"].map(normalize_text)
    frame["label"] = frame["label"].map(label_to_binary)
    frame["text1"] = frame.apply(
        lambda row: (
            f"{row['phrase1']}. Context: "
            f"{truncate_context(row['sentence1'])}"
        ),
        axis=1,
    )
    frame["text2"] = frame.apply(
        lambda row: (
            f"{row['phrase2']}. Context: "
            f"{truncate_context(row['sentence2'])}"
        ),
        axis=1,
    )
    frame["_key"] = (
        frame["text1"].str.casefold()
        + " || "
        + frame["text2"].str.casefold()
    )

    initial_count = len(frame)
    frame = frame.drop_duplicates(subset=["_key"], keep="first")
    duplicate_count = initial_count - len(frame)

    conflict_mask = frame.groupby("_key")["label"].transform("nunique") > 1
    conflict_count = int(conflict_mask.sum())
    frame = frame.loc[~conflict_mask].copy()

    dicotrain = pd.read_csv(TRAIN_PATH)
    dicodev = pd.read_csv(DEV_PATH)
    dico = pd.concat([dicotrain, dicodev], ignore_index=True)
    official_pairs = set()
    official_ngrams = set()

    for row in dico.itertuples(index=False):
        first = normalize_text(row.text1).casefold()
        second = normalize_text(row.text2).casefold()
        official_pairs.add((first, second))
        official_pairs.add((second, first))
        words = (first + " " + second).split()
        official_ngrams.update(
            " ".join(words[index:index + 10])
            for index in range(max(0, len(words) - 9))
        )

    overlap_mask = []
    for row in frame.itertuples(index=False):
        phrase_pair = (
            row.phrase1.casefold(),
            row.phrase2.casefold(),
        )
        reverse_pair = (phrase_pair[1], phrase_pair[0])
        context_pair = (
            row.text1.casefold(),
            row.text2.casefold(),
        )
        context_reverse = (context_pair[1], context_pair[0])
        words = (
            normalize_text(row.sentence1).casefold()
            + " "
            + normalize_text(row.sentence2).casefold()
        ).split()
        context_ngrams = {
            " ".join(words[index:index + 10])
            for index in range(max(0, len(words) - 9))
        }
        overlap_mask.append(
            phrase_pair in official_pairs
            or reverse_pair in official_pairs
            or context_pair in official_pairs
            or context_reverse in official_pairs
            or bool(context_ngrams & official_ngrams)
        )

    overlap_count = int(sum(overlap_mask))
    frame = frame.loc[
        [not value for value in overlap_mask]
    ].copy()

    positives = frame.loc[frame["label"] == 1]
    negatives = frame.loc[frame["label"] == 0]
    per_class = min(
        PIC_MAX_PER_CLASS,
        len(positives),
        len(negatives),
    )
    assert per_class >= 100, (
        "Not enough balanced PiC samples after filtering."
    )

    sampled = pd.concat(
        [
            positives.sample(
                n=per_class,
                random_state=SEED,
            ),
            negatives.sample(
                n=per_class,
                random_state=SEED,
            ),
        ]
    ).sample(
        frac=1.0,
        random_state=SEED,
    ).reset_index(drop=True)

    sampled["instance_id"] = [
        f"pic_{index:06d}"
        for index in range(len(sampled))
    ]
    output_frame = sampled[
        ["instance_id", "text1", "text2", "label"]
    ].copy()
    output_path = OUTPUT_ROOT / "pic_aux_train_clean.csv"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(output_path, index=False)

    manifest = {
        "initial_rows": initial_count,
        "removed_exact_duplicates": duplicate_count,
        "removed_conflicting_rows": conflict_count,
        "removed_dico_overlap": overlap_count,
        "selected_per_class": per_class,
        "selected_total": len(output_frame),
        "output_path": str(output_path),
        "license": "CC-BY-NC-4.0",
        "label_semantics": "1=similar, 0=not_similar",
    }
    (OUTPUT_ROOT / "pic_aux_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print("PiC preprocessing manifest:", manifest)
    return output_path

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


PIC_TRAIN_PATH = prepare_pic_data() if PIC_ENABLED else None


def replace_once(text, old, new, description):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Patch target {description!r} occurred {count} times; "
            "expected once."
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
    print(f"Resolved data file: {required_path}")


# =========================================================
# Clone repository.
# =========================================================
REPO_DIR = Path(
    tempfile.mkdtemp(
        prefix="dico_hinge_jpc_repo_",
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
# Add --pair_consistency_margin to the remote CLI.
# =========================================================
main_source = main_file.read_text(encoding="utf-8")

main_source = replace_once(
    main_source,
    '    parser.add_argument("--pair_consistency_weight", '
    'type=float, default=0.0, help="Reversal-consistency KL weight '
    'for paired second-stage training.")\n',
    '''    parser.add_argument("--pair_consistency_weight", type=float, default=0.0, help="Reversal-consistency KL weight for paired second-stage training.")
    parser.add_argument(
        "--pair_consistency_margin",
        type=float,
        default=0.0,
        help="Only penalize pair JSD above this margin.",
    )
    parser.add_argument(
        "--pic_train_path",
        type=str,
        help="Preprocessed PiC phrase-similarity auxiliary CSV.",
    )
    parser.add_argument(
        "--pic_weight",
        type=float,
        default=0.0,
        help="Binary PiC auxiliary loss weight.",
    )
    parser.add_argument(
        "--pic_batch_every",
        type=int,
        default=4,
        help="Add one PiC auxiliary batch every N main batches.",
    )
''',
    "pair consistency margin argument",
)

main_source = replace_once(
    main_source,
    '        "pair_consistency_weight": args.pair_consistency_weight,\n',
    '        "pair_consistency_weight": args.pair_consistency_weight,\n'
    '        "pair_consistency_margin": args.pair_consistency_margin,\n'
    '        "pic_train_path": args.pic_train_path,\n'
    '        "pic_weight": args.pic_weight,\n'
    '        "pic_batch_every": args.pic_batch_every,\n',
    "pair consistency margin config",
)

main_file.write_text(main_source, encoding="utf-8")


# =========================================================
# Patch trainer: Hinge-JPC and FP32 full fine-tuning.
# =========================================================
trainer_source = trainer_file.read_text(encoding="utf-8")

trainer_source = replace_once(
    trainer_source,
    '''            self.train_dataloader = DataLoader(dataset=self.train_dataset, batch_size=int(params["batch_size"]), collate_fn=self.train_dataset.collate_fn, sampler=RandomSampler(self.train_dataset, generator=self.g), num_workers=0)
            if params["do_dev"]:
''',
    '''            self.train_dataloader = DataLoader(dataset=self.train_dataset, batch_size=int(params["batch_size"]), collate_fn=self.train_dataset.collate_fn, sampler=RandomSampler(self.train_dataset, generator=self.g), num_workers=0)

            self.pic_dataloader = None
            pic_train_path = params.get("pic_train_path")
            if pic_train_path:
                pic_frame = pd.read_csv(str(pic_train_path))
                required_pic_columns = {
                    "instance_id",
                    "text1",
                    "text2",
                    "label",
                }
                missing_pic_columns = (
                    required_pic_columns - set(pic_frame.columns)
                )
                if missing_pic_columns:
                    raise ValueError(
                        "PiC auxiliary CSV is missing columns: "
                        + ", ".join(sorted(missing_pic_columns))
                    )
                pic_texts = np.asarray(
                    list(
                        zip(
                            pic_frame["text1"].astype(str),
                            pic_frame["text2"].astype(str),
                        )
                    ),
                    dtype=object,
                )
                pic_labels = pic_frame["label"].to_numpy(
                    dtype=np.int64
                )
                pic_ids = pic_frame["instance_id"].astype(str).to_numpy()
                pic_tokenized = self.model.tokenize(data=pic_texts)
                self.pic_dataset = NLIDataset(
                    X=pic_tokenized,
                    labels=pic_labels,
                    ids=pic_ids,
                    device=self.device,
                )
                self.pic_dataloader = DataLoader(
                    dataset=self.pic_dataset,
                    batch_size=int(params["batch_size"]),
                    collate_fn=self.pic_dataset.collate_fn,
                    sampler=RandomSampler(
                        self.pic_dataset,
                        generator=self.g,
                    ),
                    num_workers=0,
                )
                print(
                    "PiC auxiliary dataset loaded: "
                    f"{len(self.pic_dataset)} samples"
                )

            if params["do_dev"]:
''',
    "PiC auxiliary dataloader",
)

old_pair_loss_block = '''            pair_losses.append(
                0.5 * (first_to_midpoint + second_to_midpoint)
            )
'''

new_pair_loss_block = '''            pair_jsd = 0.5 * (
                first_to_midpoint + second_to_midpoint
            )
            pair_margin = float(
                self.params.get("pair_consistency_margin", 0.0)
            )
            pair_losses.append(
                torch.relu(pair_jsd - pair_margin)
            )
'''

trainer_source = replace_once(
    trainer_source,
    old_pair_loss_block,
    new_pair_loss_block,
    "hinge pair JSD",
)

trainer_source = replace_once(
    trainer_source,
    '''        pair_consistency_weight = float(
            self.params.get("pair_consistency_weight", 0.0)
        )
''',
    '''        pair_consistency_weight = float(
            self.params.get("pair_consistency_weight", 0.0)
        )
        pic_weight = float(
            self.params.get("pic_weight", 0.0)
        )
        pic_batch_every = max(
            1,
            int(self.params.get("pic_batch_every", 4)),
        )
''',
    "PiC auxiliary weights",
)

trainer_source = replace_once(
    trainer_source,
    '''        trainable_parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError("No trainable parameters were found.")
''',
    '''        self.pic_head = None
        if pic_weight > 0:
            if self.pic_dataloader is None:
                raise ValueError(
                    "pic_weight > 0 requires pic_train_path."
                )
            self.pic_head = torch.nn.Linear(
                int(self.model.emb_size),
                2,
            ).to(self.device)

        trainable_parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]
        if self.pic_head is not None:
            trainable_parameters += list(
                self.pic_head.parameters()
            )
        if not trainable_parameters:
            raise RuntimeError("No trainable parameters were found.")
''',
    "PiC auxiliary head",
)

trainer_source = replace_once(
    trainer_source,
    '''            self.model.train()
            epoch_loss = 0.0
            epoch_scl_loss = 0.0
            scl_steps = 0
            epoch_consistency_loss = 0.0
            epoch_negative_mass_loss = 0.0
            consistency_steps = 0
            negative_mass_steps = 0
            optimizer.zero_grad(set_to_none=True)
''',
    '''            self.model.train()
            pic_iterator = (
                iter(self.pic_dataloader)
                if self.pic_dataloader is not None
                else None
            )
            epoch_loss = 0.0
            epoch_pic_loss = 0.0
            pic_steps = 0
            epoch_scl_loss = 0.0
            scl_steps = 0
            epoch_consistency_loss = 0.0
            epoch_negative_mass_loss = 0.0
            consistency_steps = 0
            negative_mass_steps = 0
            optimizer.zero_grad(set_to_none=True)
''',
    "PiC auxiliary epoch setup",
)

trainer_source = replace_once(
    trainer_source,
    '''                    if pair_consistency_weight > 0 or negative_mass_penalty_weight > 0:
''',
    '''                    if (
                        self.pic_head is not None
                        and batch_index % pic_batch_every == 0
                    ):
                        try:
                            pic_batch = next(pic_iterator)
                        except StopIteration:
                            pic_iterator = iter(self.pic_dataloader)
                            pic_batch = next(pic_iterator)

                        pic_model_batch = {
                            key: value
                            for key, value in pic_batch.items()
                            if key != "labels"
                        }
                        self.model.forward(
                            batch=pic_model_batch,
                            device=self.device,
                        )
                        pic_features = self.model.classifier_features()
                        pic_logits = self.pic_head(pic_features)
                        pic_loss = F.cross_entropy(
                            pic_logits,
                            pic_batch["labels"].view(-1),
                        )
                        loss = loss + pic_weight * pic_loss
                        epoch_pic_loss += pic_loss.item()
                        pic_steps += 1

                    if pair_consistency_weight > 0 or negative_mass_penalty_weight > 0:
''',
    "PiC auxiliary loss",
)

trainer_source = replace_once(
    trainer_source,
    '''            avg_loss = epoch_loss / train_data_len
            print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")
''',
    '''            avg_loss = epoch_loss / train_data_len
            print(f"Epoch {epoch + 1} average loss: {avg_loss:.4f}")
            if self.pic_head is not None and pic_steps > 0:
                print(
                    f"Epoch {epoch + 1} average PiC auxiliary loss: "
                    f"{epoch_pic_loss / pic_steps:.4f}"
                )
''',
    "PiC auxiliary logging",
)

trainer_file.write_text(trainer_source, encoding="utf-8")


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
            # AdamW and GradScaler require FP32 master weights.
            model_kwargs["torch_dtype"] = torch.float32
            # The NLI checkpoint has a three-label classifier while
            # DiCo-NLI needs four labels. Keep the pretrained encoder,
            # pooler, and non-classifier weights while replacing the head.
            model_kwargs["ignore_mismatched_sizes"] = True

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
print("Hinge-JPC 代码补丁应用成功")


# =========================================================
# Train.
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
    "pair_consistency_weight": PAIR_CONSISTENCY_WEIGHT,
    "pair_consistency_margin": PAIR_CONSISTENCY_MARGIN,
    "pic_train_path": (
        str(PIC_TRAIN_PATH)
        if PIC_TRAIN_PATH is not None
        else None
    ),
    "pic_weight": PIC_AUX_WEIGHT,
    "pic_batch_every": PIC_BATCH_EVERY,
    "micro_batch_size": MICRO_BATCH_SIZE,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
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
    str(PAIR_CONSISTENCY_WEIGHT),
    "--pair_consistency_margin",
    str(PAIR_CONSISTENCY_MARGIN),
    "--pic_train_path",
    (
        str(PIC_TRAIN_PATH)
        if PIC_TRAIN_PATH is not None
        else ""
    ),
    "--pic_weight",
    str(PIC_AUX_WEIGHT),
    "--pic_batch_every",
    str(PIC_BATCH_EVERY),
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
# Evaluate every checkpoint with bias calibration.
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

eligible = [
    row
    for row in pareto
    if (
        row["hard_cons"] >= 0.8556
        and row["soft_cons"] >= 0.8900
    )
]

if eligible:
    best_balanced = max(
        eligible,
        key=lambda row: (
            row["weighted_f1"],
            min(row[name] for name in metric_names),
            -abs(row["bias"]),
        ),
    )
    selection_policy = (
        "Maximize F1 subject to HardCons >= 0.8556 and "
        "SoftCons >= 0.8900"
    )
else:
    best_balanced = max(
        pareto,
        key=lambda row: (
            min(row[name] for name in metric_names),
            row["weighted_f1"],
            row["hard_cons"],
            -abs(row["bias"]),
        ),
    )
    selection_policy = (
        "No candidate met both metric floors; use Pareto maximin"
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

selected_result = best_f1

selection = {
    "official_ranking_primary_metric": "weighted_f1",
    "exported_selection": "best_f1",
    "best_balanced_selection_rule": selection_policy,
    "best_balanced": best_balanced,
    "best_f1_on_pareto_frontier": best_f1,
    "selected_result": selected_result,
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
# Export a single best model for a Kaggle Dataset.
# =========================================================
if BEST_DATASET_ROOT.exists():
    shutil.rmtree(BEST_DATASET_ROOT)
BEST_DATASET_ROOT.mkdir(parents=True, exist_ok=True)

best_checkpoint = Path(selected_result["checkpoint"])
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
        selected_result["bias"]
    )

model.save_pretrained(str(export_model_dir))
tokenizer = AutoTokenizer.from_pretrained(
    str(best_checkpoint),
    local_files_only=True,
)
tokenizer.save_pretrained(str(export_model_dir))

export_config = {
    "selected_result": selected_result,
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
    f"epoch: {selected_result['epoch']} | "
    f"bias: {selected_result['bias']:+.1f}"
)
print(
    f"Weighted F1: {selected_result['weighted_f1']:.12f}"
)
print(
    f"SoftCons: {selected_result['soft_cons']:.12f}"
)
print(
    f"HardCons: {selected_result['hard_cons']:.12f}"
)
print(f"\n模型目录：{export_model_dir}")
print(f"Dataset 目录：{BEST_DATASET_ROOT}")
