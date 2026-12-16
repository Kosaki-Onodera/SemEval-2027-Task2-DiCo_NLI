from typing import Union, Dict, Tuple, Optional, List
from tqdm import tqdm
import optuna
import math
import json
import os
import random
import re
import csv
import sys
from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, SequentialSampler, RandomSampler, Subset, WeightedRandomSampler
import transformers
from transformers.modeling_outputs import SequenceClassifierOutput
from src.trainer.helpers.data_reader import read_transform_dico, label_encoder
from src.trainer.helpers.model import Model
from src.trainer.helpers.dataset_generator import NLIDataset, ReversalPairDataset
from src.trainer.helpers.evaluation import evaluate

class Trainer:
    def __init__(self, params: Dict[str, Union[str, int, float, bool, optuna.trial.Trial, None]]) -> None:
        """
        params: dictionary containing the following parameters:

            - seed: int, random seed for reproducibility.
            - max_length: int, maximum length to use by one of the truncation/padding parameters.
            - do_train: bool, whether to train the model.
            - train_path (optional): str, path to the training dataset.
            - do_dev: bool, whether to evaluate the model on the development set.
            - dev_path (optional): str, path to the development dataset.
            - do_test: bool, whether to evaluate the model on the test set.
            - test_path (optional): str, path to the test dataset.

            - model_path: str, a path to a directory containing model weights saved using save_pretrained() method or a model id of a pretrained model hosted inside a model repo on huggingface.co.
            - tokenizer_path: str, a path to a directory containing vocabulary files required by the tokenizer saved using the save_pretrained() method or a the model id of a predefined tokenizer hosted inside a model repo on huggingface.co.
                - num_labels (derived from experiment): int, number of labels for classification.

            - dropout (optional): float, dropout rate for the classifier layer.
            - warmup_pcrt (optional): float, percentage of training steps to use for linear learning rate warmup.
            - lr (optional): float, learning rate for the optimizer.
            - batch_size (optional): int, batch size for training and evaluation.
            - wd (optional): float, weight decay for the optimizer.
            - num_epochs (optional): int, number of training epochs.

            - optuna (optional): optuna.trial.Trial object, for hyperparameter optimization.
            - save_path (optional): str, path to save the trained model.
            - epoch_to_stop (optional): int, Epoch number to stop training in case intermediate saving is desired.
            - results_dir: str, directory where timestamped prediction CSV files will be written.
            - reference_path (optional): str, hidden reference CSV for official DiCo-NLI scoring.

        """
        self.params = params
        self.params.setdefault("optuna", None)
        self.params.setdefault("results_dir", "results")
        self.params.setdefault("reference_path", None)
        self.params.setdefault("gradient_accumulation_steps", 1)
        self.params.setdefault("deterministic", True)
        print(self.params)

        # Set seeds for reproducibility
        self.g: torch.Generator = self.set_seed()

        # Cuda configuration
        self.device: torch.device = self.configure_cuda()
        self.amp_dtype = self._resolve_amp_dtype(str(self.params.get("compute_dtype", "float16")))
        self.amp_enabled = (
            (
                bool(self.params.get("use_lora", False))
                or bool(self.params.get("use_amp", False))
            )
            and self.device.type == "cuda"
            and self.amp_dtype != torch.float32
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.amp_enabled and self.amp_dtype == torch.float16,
        )
        if self.amp_enabled:
            print(f"Mixed precision enabled with dtype: {self.amp_dtype}")

        # Load dico datasets
        if params["do_train"]:
            self.ids_train, self.X_train, self.y_train = self.load_dataset(path=str(params["train_path"]))
        if params["do_dev"]:
            self.ids_dev, self.X_dev, self.y_dev = self.load_dataset(path=str(params["dev_path"]))
        if params["do_test"]:
            self.ids_test, self.X_test, self.y_test = self.load_dataset(path=str(params["test_path"]))

        self.labels = label_encoder.classes_

        # Either training, development, or test data (or some combination) may be provided
        self.X_train: Optional[np.ndarray]
        self.y_train: Optional[np.ndarray]
        self.X_dev: Optional[np.ndarray]
        self.y_dev: Optional[np.ndarray]
        self.X_test: Optional[np.ndarray]
        self.y_test: Optional[np.ndarray]
        self.labels: np.ndarray

        # Initialize model
        self.params["num_labels"] = len(self.labels)
        negative_class_weight = float(self.params.get("negative_class_weight", 1.0))
        self.params["class_weights"] = [
            negative_class_weight if str(label) == "NEGATIVE_OTHER" else 1.0
            for label in self.labels
        ]
        print(
            "Class weights:",
            {
                str(label): weight
                for label, weight in zip(self.labels, self.params["class_weights"])
            },
        )
        self.model = Model(params=self.params)
        self.model.to(device=self.device)

        # Generate Datasets and Dataloaders
        if params["do_train"]:
            if (
                float(params.get("pair_consistency_weight", 0.0)) > 0
                or bool(params.get("force_paired_dataset", False))
            ):
                self.train_dataset = self._build_reversal_pair_dataset()
            else:
                self.train_dataset = self.model.tokenize(data=self.X_train)
                self.train_dataset = NLIDataset(X=self.train_dataset, labels=self.y_train, ids=self.ids_train, device=self.device)
            train_sampler = self._build_train_sampler()
            self.train_dataloader = DataLoader(dataset=self.train_dataset, batch_size=int(params["batch_size"]), collate_fn=self.train_dataset.collate_fn, sampler=train_sampler, num_workers=0)
            if params["do_dev"]:
                self.dev_dataset = self.model.tokenize(data=self.X_dev)
                self.dev_dataset = NLIDataset(X=self.dev_dataset, labels=self.y_dev, ids=self.ids_dev, device=self.device)
                self.dev_dataloader = DataLoader(dataset=self.dev_dataset, batch_size=int(params["batch_size"]), collate_fn=self.dev_dataset.collate_fn, sampler=SequentialSampler(self.dev_dataset), num_workers=0)
        if params["do_test"]:
            self.test_dataset = self.model.tokenize(data=self.X_test)
            self.test_dataset = NLIDataset(X=self.test_dataset, labels=self.y_test, ids=self.ids_test, device=self.device)
            self.test_dataloader = DataLoader(dataset=self.test_dataset, batch_size=int(params["batch_size"]), collate_fn=self.test_dataset.collate_fn, sampler=SequentialSampler(self.test_dataset), num_workers=0)

        # Either training, development, or test data (or some combination) may be provided
        self.train_dataset: Optional[Union[NLIDataset, ReversalPairDataset]]
        self.train_dataloader: Optional[DataLoader]
        self.dev_dataset: Optional[NLIDataset]
        self.dev_dataloader: Optional[DataLoader]
        self.test_dataset: Optional[NLIDataset]
        self.test_dataloader: Optional[DataLoader]

        if params["do_train"]:
            self.train_loop()

        if params["do_test"]:
            self.evaluation_loop(partition="test", print_results=True)

    def _build_train_sampler(self) -> Union[RandomSampler, WeightedRandomSampler]:
        negative_ratio = float(self.params.get("negative_sampling_ratio", 0.0))
        if negative_ratio <= 0:
            return RandomSampler(self.train_dataset, generator=self.g)

        if not 0 < negative_ratio < 1:
            raise ValueError("negative_sampling_ratio must be in (0, 1).")

        negative_index = [
            str(label) for label in self.labels
        ].index("NEGATIVE_OTHER")

        if isinstance(self.train_dataset, ReversalPairDataset):
            item_weights = []
            negative_rows = 0
            reversible_rows = 0

            for group in self.train_dataset.groups:
                if bool(group["is_reversal_pair"]):
                    item_weights.append(1.0)
                    reversible_rows += len(group["row_indices"])
                else:
                    item_weights.append(-1.0)
                    negative_rows += len(group["row_indices"])

            if negative_rows == 0 or reversible_rows == 0:
                return RandomSampler(self.train_dataset, generator=self.g)

            negative_weight = (
                negative_ratio * reversible_rows
                / ((1.0 - negative_ratio) * negative_rows)
            )
            item_weights = [
                negative_weight if weight < 0 else weight
                for weight in item_weights
            ]
            current_ratio = negative_rows / (
                negative_rows + reversible_rows
            )
        else:
            labels = np.asarray(self.y_train).reshape(-1)
            negative_rows = int((labels == negative_index).sum())
            reversible_rows = int((labels != negative_index).sum())

            if negative_rows == 0 or reversible_rows == 0:
                return RandomSampler(self.train_dataset, generator=self.g)

            negative_weight = (
                negative_ratio * reversible_rows
                / ((1.0 - negative_ratio) * negative_rows)
            )
            item_weights = [
                negative_weight
                if int(label) == negative_index
                else 1.0
                for label in labels
            ]
            current_ratio = negative_rows / len(labels)

        print(
            "Negative oversampling enabled: "
            f"current={current_ratio:.4f}, target={negative_ratio:.4f}, "
            f"NEGATIVE weight={negative_weight:.4f}"
        )
        return WeightedRandomSampler(
            weights=item_weights,
            num_samples=len(self.train_dataset),
            replacement=True,
            generator=self.g,
        )
        
    def set_seed(self) -> torch.Generator:
        # https://docs.pytorch.org/docs/stable/notes/randomness.html
        # https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/trainer_utils.py#L61
        seed = int(self.params["seed"])
        transformers.set_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        os.environ["PYTHONHASHSEED"] = str(seed)
        use_deterministic = bool(self.params["deterministic"]) and not bool(self.params.get("load_in_4bit", False))
        if use_deterministic:
            os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            os.environ["ASCEND_LAUNCH_BLOCKING"] = "1"
            os.environ["HCCL_DETERMINISTIC"] = "1"
            os.environ["FLASH_ATTENTION_DETERMINISTIC"] = "1"
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        else:
            print("Deterministic PyTorch algorithms disabled.")
            torch.use_deterministic_algorithms(False)
        g = torch.Generator()
        g.manual_seed(seed)
        return g

    def configure_cuda(self) -> torch.device:
        cuda: bool = torch.cuda.is_available()
        device: torch.device = torch.device("cuda" if cuda else "cpu")
        print("\nRunning on device: {}".format(device))
        if cuda:
            print("CUDA device count: {}".format(torch.cuda.device_count()))
            print("CUDA current device: {}".format(torch.cuda.current_device()))
            print("CUDA device 0: {}".format(torch.cuda.device(0)))
            print("CUDA device 0 name: {}".format(torch.cuda.get_device_name(0)))
            print()
        return device

    @staticmethod
    def _resolve_amp_dtype(name: str) -> torch.dtype:
        dtypes = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if name not in dtypes:
            raise ValueError(f"Unsupported compute dtype: {name}")
        return dtypes[name]

    def load_dataset(self, path: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        ids, X, y = read_transform_dico(path=path)
        ids: np.ndarray
        X: np.ndarray
        y: Optional[np.ndarray]

        print(f"Dataset loaded. Path: {path}")
        print(f"Shape of X: {X.shape}")
        if y is not None:
            print(f"Shape of y: {y.shape}")
        else:
            print("No labels provided in the dataset.")
        print()

        return ids, X, y

    def _build_reversal_pair_dataset(self) -> ReversalPairDataset:
        reference_path = self.params.get("train_reference_path")
        if reference_path is None:
            raise ValueError("--train_reference_path is required for pair consistency training.")

        reference = pd.read_csv(str(reference_path))
        required_columns = {
            "instance_id",
            "pair_id",
            "text1",
            "text2",
            "reverse_pair_id",
            "label",
        }
        missing = required_columns - set(reference.columns)
        if missing:
            raise ValueError(
                "Training reference is missing columns: "
                + ", ".join(sorted(missing))
            )

        records = reference.to_dict(orient="records")
        by_id = {
            str(record["instance_id"]): record
            for record in records
        }
        seen_ids: set[str] = set()
        ordered_records = []
        groups = []

        for record in records:
            instance_id = str(record["instance_id"])
            if instance_id in seen_ids:
                continue

            reverse_pair_id = record.get("reverse_pair_id")
            if reverse_pair_id is None or pd.isna(reverse_pair_id) or not str(reverse_pair_id).strip():
                seen_ids.add(instance_id)
                row_index = len(ordered_records)
                ordered_records.append(record)
                groups.append(
                    {
                        "row_indices": [row_index],
                        "is_reversal_pair": False,
                    }
                )
                continue

            reverse_id = str(reverse_pair_id)
            if reverse_id not in by_id:
                raise ValueError(
                    f"reverse_pair_id {reverse_id!r} from {instance_id!r} was not found."
                )
            reverse_record = by_id[reverse_id]
            first_index = len(ordered_records)
            ordered_records.extend([record, reverse_record])
            groups.append(
                {
                    "row_indices": [first_index, first_index + 1],
                    "is_reversal_pair": True,
                }
            )
            seen_ids.update({instance_id, reverse_id})

        texts = np.asarray(
            [
                [
                    re.sub(r"\s+", " ", str(record["text1"])).strip(),
                    re.sub(r"\s+", " ", str(record["text2"])).strip(),
                ]
                for record in ordered_records
            ],
            dtype=object,
        )
        ids = np.asarray(
            [str(record["instance_id"]) for record in ordered_records],
            dtype=object,
        )
        labels = label_encoder.transform(
            [str(record["label"]) for record in ordered_records]
        )
        tokenized = self.model.tokenize(data=texts)

        reversal_pairs = sum(int(group["is_reversal_pair"]) for group in groups)
        singles = len(groups) - reversal_pairs
        print(
            f"Paired dataset loaded. Groups: {len(groups)}, "
            f"reversal pairs: {reversal_pairs}, singles: {singles}"
        )
        return ReversalPairDataset(
            X=tokenized,
            ids=ids,
            labels=labels,
            groups=groups,
            device=self.device,
        )
    
    def train_loop(self) -> None:
        lr = float(self.params["lr"])
        weight_decay = float(self.params["wd"])
        num_epochs = int(self.params["num_epochs"])
        warmup_pct = float(self.params["warmup_pcrt"])
        gradient_accumulation_steps = int(self.params["gradient_accumulation_steps"])
        ce_weight = float(self.params.get("ce_weight", 1.0))
        log_every_steps = int(self.params.get("log_every_steps", 50))
        rdrop_alpha = float(self.params.get("rdrop_alpha", 0.0))
        scl_weight = float(self.params.get("scl_weight", 0.0))
        pair_scl_weight = float(self.params.get("pair_scl_weight", 0.0))
        scl_temperature = float(self.params.get("scl_temperature", 0.07))
        scl_min_queue_size = int(self.params.get("scl_min_queue_size", 64))
        scl_queue_size = int(self.params.get("scl_queue_size", 512))
        scl_per_class_queue_size = int(self.params.get("scl_per_class_queue_size", 128))
        scl_initial_per_class = int(self.params.get("scl_initial_per_class", 32))
        pair_consistency_weight = float(
            self.params.get("pair_consistency_weight", 0.0)
        )
        negative_mass_penalty_weight = float(
            self.params.get("negative_mass_penalty_weight", 0.0)
        )
        scl_queues: List[deque] = [
            deque(maxlen=scl_per_class_queue_size)
            for _ in self.labels
        ]
        projection_size = int(self.model.emb_size)
        self.reversal_projection = torch.nn.Linear(
            projection_size,
            projection_size,
            bias=False,
        ).to(self.device)
        with torch.no_grad():
            self.reversal_projection.weight.copy_(
                torch.eye(
                    projection_size,
                    dtype=self.reversal_projection.weight.dtype,
                    device=self.device,
                )
            )

        trainable_parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ] + list(self.reversal_projection.parameters())
        if not trainable_parameters:
            raise RuntimeError("No trainable parameters were found.")

        optimizer = torch.optim.AdamW(
            params=trainable_parameters,
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-6,
        )

        train_data_len: int = len(self.train_dataloader)
        optimizer_steps_per_epoch = math.ceil(train_data_len / gradient_accumulation_steps)
        total_training_steps: int = optimizer_steps_per_epoch * num_epochs
        warmup_steps = int(total_training_steps * warmup_pct)

        scheduler = transformers.get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_training_steps,
        )

        print("\nStarting training loop:")
        print(f"Micro-batch size: {self.params['batch_size']}")
        print(f"Gradient accumulation steps: {gradient_accumulation_steps}")
        print(f"CE weight: {ce_weight}")
        print(f"Progress log interval: every {log_every_steps} micro-batches")
        print(f"R-Drop alpha: {rdrop_alpha}")
        print(f"SCL weight: {scl_weight}")
        print(f"Pair-aware SCL weight: {pair_scl_weight}")
        print(f"SCL temperature: {scl_temperature}")
        print(
            "SCL queue: "
            f"{scl_per_class_queue_size} per class, "
            f"prefill {scl_initial_per_class} per class"
        )
        print(f"Configured total SCL queue size: {scl_queue_size}")
        print(f"Pair consistency weight: {pair_consistency_weight}")
        print(f"NEGATIVE mass penalty weight: {negative_mass_penalty_weight}")
        print(
            "Effective batch size: "
            f"{int(self.params['batch_size']) * gradient_accumulation_steps}"
        )
        print(f"Trainable parameters: {sum(parameter.numel() for parameter in trainable_parameters):,}")

        for epoch in range(num_epochs):
            print(f"\n>>> Epoch {epoch + 1}/{num_epochs}")
            if scl_weight > 0 or pair_scl_weight > 0:
                self._refresh_scl_queues(
                    queues=scl_queues,
                    samples_per_class=scl_initial_per_class,
                    epoch=epoch,
                )
            self.model.train()
            epoch_loss = 0.0
            epoch_ce_loss = 0.0
            epoch_rdrop_loss = 0.0
            epoch_scl_loss = 0.0
            scl_steps = 0
            epoch_pair_scl_loss = 0.0
            pair_scl_steps = 0
            epoch_consistency_loss = 0.0
            epoch_negative_mass_loss = 0.0
            consistency_steps = 0
            negative_mass_steps = 0
            optimizer.zero_grad(set_to_none=True)

            for batch_index, batch in enumerate(tqdm(self.train_dataloader), start=1):
                with torch.autocast(
                    device_type="cuda",
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    outputs: SequenceClassifierOutput = self.model.forward(batch=batch, device=self.device)
                    second_outputs: Optional[SequenceClassifierOutput] = None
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
                        loss = ce_weight * ce_loss + rdrop_alpha * kl_loss
                        epoch_rdrop_loss += kl_loss.item()
                    else:
                        ce_loss = outputs.loss
                        loss = ce_weight * ce_loss
                    epoch_ce_loss += ce_loss.item()

                    if scl_weight > 0 or pair_scl_weight > 0:
                        features = self.model.classifier_features()
                        batch_labels = batch["labels"].detach().view(-1)
                        batch_pair_ids = [
                            str(instance_id).split("__", 1)[0]
                            for instance_id in batch["ids"]
                        ]
                        queue_entries = [
                            entry
                            for class_queue in scl_queues
                            for entry in class_queue
                        ]

                        if scl_weight > 0:
                            contrastive_loss = self._queue_supervised_contrastive_loss(
                                features=features,
                                labels=batch_labels,
                                pair_ids=batch_pair_ids,
                                queue_entries=queue_entries,
                                temperature=scl_temperature,
                                min_queue_size=scl_min_queue_size,
                            )
                            if contrastive_loss is not None:
                                loss = loss + scl_weight * contrastive_loss
                                epoch_scl_loss += contrastive_loss.item()
                                scl_steps += 1

                        if pair_scl_weight > 0:
                            pair_aware_loss = self._pair_aware_scl_loss(
                                features=features,
                                pair_groups=batch["pair_groups"],
                                queue_entries=queue_entries,
                                temperature=scl_temperature,
                                min_queue_size=scl_min_queue_size,
                            )
                            if pair_aware_loss is not None:
                                loss = loss + pair_scl_weight * pair_aware_loss
                                epoch_pair_scl_loss += pair_aware_loss.item()
                                pair_scl_steps += 1

                        normalized_features = torch.nn.functional.normalize(
                            features.detach().float(),
                            dim=-1,
                        )
                        for feature, label, pair_id in zip(
                            normalized_features,
                            batch_labels.tolist(),
                            batch_pair_ids,
                        ):
                            label_index = int(label)
                            scl_queues[label_index].append(
                                (feature, label_index, pair_id)
                            )

                    if pair_consistency_weight > 0 or negative_mass_penalty_weight > 0:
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

                epoch_loss += loss.item()
                scaled_loss = self.scaler.scale(loss) / gradient_accumulation_steps
                scaled_loss.backward()

                should_update = (
                    batch_index % gradient_accumulation_steps == 0
                    or batch_index == train_data_len
                )
                if should_update:
                    if self.scaler.is_enabled():
                        self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(parameters=trainable_parameters, max_norm=1.0)
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if (
                    batch_index % log_every_steps == 0
                    or batch_index == train_data_len
                ):
                    current_lr = scheduler.get_last_lr()[0]
                    gpu_memory = "CPU"

                    if torch.cuda.is_available():
                        gpu_memory = (
                            f"{torch.cuda.memory_allocated() / 1024**3:.2f} GiB"
                        )

                    print(
                        f"Epoch {epoch + 1}/{num_epochs} "
                        f"progress: {batch_index}/{train_data_len} "
                        f"batch | loss={loss.item():.6f} "
                        f"| lr={current_lr:.3e} "
                        f"| GPU={gpu_memory}",
                        flush=True,
                    )

            avg_loss = epoch_loss / train_data_len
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
            if scl_weight > 0 and scl_steps > 0:
                print(f"Epoch {epoch + 1} average SCL loss: {epoch_scl_loss / scl_steps:.4f}")
            if pair_scl_weight > 0 and pair_scl_steps > 0:
                print(
                    f"Epoch {epoch + 1} average pair-aware SCL loss: "
                    f"{epoch_pair_scl_loss / pair_scl_steps:.4f}"
                )
            if pair_consistency_weight > 0 and consistency_steps > 0:
                print(
                    f"Epoch {epoch + 1} average reversal consistency loss: "
                    f"{epoch_consistency_loss / consistency_steps:.4f}"
                )
            if negative_mass_penalty_weight > 0 and negative_mass_steps > 0:
                print(
                    f"Epoch {epoch + 1} average NEGATIVE mass loss: "
                    f"{epoch_negative_mass_loss / negative_mass_steps:.4f}"
                )

            if self.params["do_dev"]:
                results:Dict[str, Union[float, np.ndarray]] = self.evaluation_loop(partition="dev", print_results=True, tag=f"epoch{epoch + 1}")
                if self.params["optuna"] is not None:
                    
                    # Set another metric to report if needed 

                    self.params["optuna"].report(value=results["f1_weighted"], step=(epoch + 1))
                    if self.params["optuna"].should_prune():
                        raise optuna.TrialPruned()

            if (
                self.params.get("save_path") is not None
                and (
                    self.params.get("use_lora", False)
                    or self.params.get("save_each_epoch", False)
                )
            ):
                checkpoint_path = Path(str(self.params["save_path"])) / "checkpoints" / f"epoch_{epoch + 1}"
                checkpoint_path.mkdir(parents=True, exist_ok=True)
                checkpoint_kind = "LoRA adapter" if self.params.get("use_lora", False) else "full model"
                print(f"Saving {checkpoint_kind} for epoch {epoch + 1} to: {checkpoint_path}")
                self.model.save(path=str(checkpoint_path))
                if pair_scl_weight > 0:
                    torch.save(
                        self.reversal_projection.state_dict(),
                        checkpoint_path / "reversal_projection.pt",
                    )
            
            if self.params["epoch_to_stop"] is not None and (epoch + 1) == int(self.params["epoch_to_stop"]):
                print(f"Stopping at epoch {epoch + 1} as specified.")
                break
            
        if self.params["save_path"] is not None:
            print(f"Saving model in path: {self.params['save_path']}")
            self.model.save(path=str(self.params["save_path"]))
            if pair_scl_weight > 0:
                torch.save(
                    self.reversal_projection.state_dict(),
                    Path(str(self.params["save_path"]))
                    / "reversal_projection.pt",
                )
            config_path = Path(str(self.params["save_path"])) / "training_config.json"
            config_path.write_text(
                json.dumps(
                    {
                        "params": {
                            key: value
                            for key, value in self.params.items()
                            if key != "optuna"
                        },
                        "labels": [str(label) for label in self.labels],
                        "torch_version": torch.__version__,
                        "transformers_version": transformers.__version__,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"Training config written to: {config_path}")

        if torch.cuda.is_available():
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"Peak CUDA memory allocated during training: {peak_gib:.2f} GiB")

    @staticmethod
    def _symmetric_kl(first_logits: torch.Tensor, second_logits: torch.Tensor) -> torch.Tensor:
        first_log_probs = F.log_softmax(first_logits.float(), dim=-1)
        second_log_probs = F.log_softmax(second_logits.float(), dim=-1)
        first_probs = first_log_probs.exp()
        second_probs = second_log_probs.exp()
        forward_kl = F.kl_div(
            first_log_probs,
            second_probs,
            reduction="batchmean",
        )
        reverse_kl = F.kl_div(
            second_log_probs,
            first_probs,
            reduction="batchmean",
        )
        return 0.5 * (forward_kl + reverse_kl)

    def _pair_aware_scl_loss(
        self,
        *,
        features: torch.Tensor,
        pair_groups: List[Dict[str, Union[int, bool]]],
        queue_entries: List[Tuple[torch.Tensor, int, str]],
        temperature: float,
        min_queue_size: int,
    ) -> Optional[torch.Tensor]:
        if len(queue_entries) < min_queue_size:
            return None

        if features.shape[0] == 0:
            return None

        feature_values = features.float()
        anchor_features = F.normalize(feature_values, dim=-1)
        projected_features = F.normalize(
            self.reversal_projection(feature_values),
            dim=-1,
        )
        queue_features = torch.stack(
            [entry[0] for entry in queue_entries]
        ).to(device=feature_values.device)
        projected_queue = F.normalize(
            self.reversal_projection(queue_features.float()),
            dim=-1,
        )
        projection_keys = torch.cat(
            [projected_queue, projected_features],
            dim=0,
        )
        queue_offset = projected_queue.shape[0]

        pair_losses = []

        for group in pair_groups:
            if not bool(group["is_reversal_pair"]):
                continue

            start = int(group["start"])
            end = int(group["end"])
            if end - start != 2:
                continue

            for anchor_index, positive_index in (
                (start, end - 1),
                (end - 1, start),
            ):
                logits = (
                    anchor_features[anchor_index]
                    @ projection_keys.transpose(0, 1)
                ) / temperature

                # Remove the anchor itself from the denominator.
                self_key_index = queue_offset + anchor_index
                logits = logits.index_fill(
                    0,
                    torch.tensor(
                        [self_key_index],
                        device=logits.device,
                    ),
                    float("-inf"),
                )

                target = torch.tensor(
                    [queue_offset + positive_index],
                    device=logits.device,
                )
                pair_losses.append(
                    F.cross_entropy(
                        logits.unsqueeze(0),
                        target,
                    )
                )

        if not pair_losses:
            return None

        return torch.stack(pair_losses).mean()

    def _reversal_consistency_losses(
        self,
        *,
        logits: torch.Tensor,
        pair_groups: List[Dict[str, Union[int, bool]]],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        reversible_labels = [
            "BACKWARD_ENTAILMENT",
            "EQUIVALENCE",
            "FORWARD_ENTAILMENT",
        ]
        class_names = [str(label) for label in self.labels]
        negative_index = class_names.index("NEGATIVE_OTHER")
        reversible_indices = [
            class_names.index(label)
            for label in reversible_labels
        ]
        reverse_class_order = [
            reversible_labels.index(
                {
                    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
                    "EQUIVALENCE": "EQUIVALENCE",
                    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
                }[label]
            )
            for label in reversible_labels
        ]

        pair_losses = []
        negative_mass_losses = []
        for group in pair_groups:
            if not bool(group["is_reversal_pair"]):
                continue
            start = int(group["start"])
            end = int(group["end"])
            if end - start != 2:
                raise ValueError("A reversal pair group must contain exactly two rows.")

            reversible_logits = logits[start:end][:, reversible_indices].float()
            first_probs = torch.softmax(reversible_logits[0], dim=-1)
            second_probs = torch.softmax(reversible_logits[1], dim=-1)
            reversed_second_probs = second_probs[reverse_class_order]
            midpoint = 0.5 * (first_probs + reversed_second_probs)
            midpoint_log = midpoint.clamp_min(1e-8).log()
            first_to_midpoint = F.kl_div(
                midpoint_log,
                first_probs,
                reduction="sum",
            )
            second_to_midpoint = F.kl_div(
                midpoint_log,
                reversed_second_probs,
                reduction="sum",
            )
            pair_jsd = 0.5 * (
                first_to_midpoint + second_to_midpoint
            )
            margin = float(
                self.params.get("pair_consistency_margin", 0.0)
            )
            if margin > 0:
                pair_losses.append(
                    torch.relu(pair_jsd - margin)
                )
            else:
                pair_losses.append(pair_jsd)
            full_probabilities = torch.softmax(
                logits[start:end].float(),
                dim=-1,
            )
            negative_probabilities = full_probabilities[:, negative_index].clamp(
                max=1.0 - 1e-6
            )
            negative_mass_losses.append(
                -0.5
                * (
                    torch.log1p(-negative_probabilities[0])
                    + torch.log1p(-negative_probabilities[1])
                )
            )

        if not pair_losses:
            return None, None
        return (
            torch.stack(pair_losses).mean(),
            torch.stack(negative_mass_losses).mean(),
        )

    def _refresh_scl_queues(
        self,
        *,
        queues: List[deque],
        samples_per_class: int,
        epoch: int,
    ) -> None:
        if isinstance(self.train_dataset, ReversalPairDataset):
            for class_queue in queues:
                class_queue.clear()
            print(
                "SCL queue prefill deferred because the paired dataset "
                "uses group indices; the queue will fill during training."
            )
            return

        for class_queue in queues:
            class_queue.clear()

        rng = np.random.default_rng(int(self.params["seed"]) + epoch)
        self.model.eval()

        with torch.no_grad():
            for label_index in range(len(self.labels)):
                class_indices = np.flatnonzero(self.y_train == label_index)
                if len(class_indices) == 0:
                    continue

                sample_count = min(samples_per_class, len(class_indices))
                selected_indices = rng.choice(
                    class_indices,
                    size=sample_count,
                    replace=False,
                ).tolist()
                subset = Subset(self.train_dataset, selected_indices)
                loader = DataLoader(
                    dataset=subset,
                    batch_size=1,
                    collate_fn=self.train_dataset.collate_fn,
                    sampler=SequentialSampler(subset),
                    num_workers=0,
                )

                with torch.autocast(
                    device_type="cuda",
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    for batch in loader:
                        self.model.forward(batch=batch, device=self.device)
                        features = self.model.classifier_features()
                        feature = torch.nn.functional.normalize(
                            features.detach().float(),
                            dim=-1,
                        )[0]
                        pair_id = str(batch["ids"][0]).split("__", 1)[0]
                        queues[label_index].append(
                            (feature, label_index, pair_id)
                        )

        self.model.train()
        queue_sizes = ", ".join(
            f"{self.labels[index]}={len(queue)}"
            for index, queue in enumerate(queues)
        )
        print(f"SCL queue refreshed for epoch {epoch + 1}: {queue_sizes}")

    @staticmethod
    def _queue_supervised_contrastive_loss(
        *,
        features: torch.Tensor,
        labels: torch.Tensor,
        pair_ids: List[str],
        queue_entries: List[Tuple[torch.Tensor, int, str]],
        temperature: float,
        min_queue_size: int,
    ) -> Optional[torch.Tensor]:
        if len(queue_entries) < min_queue_size:
            return None

        query_features = torch.nn.functional.normalize(features.float(), dim=-1)
        key_features = torch.stack(
            [entry[0] for entry in queue_entries]
        ).to(device=query_features.device)
        key_labels = torch.tensor(
            [entry[1] for entry in queue_entries],
            dtype=torch.long,
            device=query_features.device,
        )
        stored_pair_ids = [entry[2] for entry in queue_entries]
        same_label = labels.view(-1, 1).eq(key_labels.view(1, -1))
        same_pair = torch.tensor(
            [
                [pair_id == stored_pair_id for stored_pair_id in stored_pair_ids]
                for pair_id in pair_ids
            ],
            dtype=torch.bool,
            device=query_features.device,
        )

        # Same-label examples from the same source pair are too easy and can leak
        # near-duplicate text into the positive set. Exclude them entirely.
        eligible = ~(same_label & same_pair)
        positive = same_label & ~same_pair
        positive_count = positive.sum(dim=1)
        valid_rows = positive_count > 0
        if not valid_rows.any():
            return None

        similarities = query_features @ key_features.transpose(0, 1)
        similarities = similarities / temperature
        similarities = similarities.masked_fill(~eligible, float("-inf"))
        log_probabilities = similarities - torch.logsumexp(
            similarities,
            dim=1,
            keepdim=True,
        )
        per_anchor_loss = -(
            log_probabilities.masked_fill(~positive, 0.0).sum(dim=1)
            / positive_count.clamp_min(1)
        )
        return per_anchor_loss[valid_rows].mean()

    def evaluation_loop(self, partition: str, print_results: bool, tag: Optional[str] = None) -> Optional[Dict[str, Union[float, np.ndarray]]]:
        self.model.eval()
        if partition == "test":
            dataloader = self.test_dataloader
        elif partition == "dev":
            dataloader = self.dev_dataloader
        else:
            raise ValueError(f"Unknown partition: {partition}")
        dataloader: DataLoader

        preds: List[int] = []
        labels: Optional[List[int]] = []
        ids: List[str] = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader):
                with torch.autocast(
                    device_type="cuda",
                    dtype=self.amp_dtype,
                    enabled=self.amp_enabled,
                ):
                    outputs: SequenceClassifierOutput = self.model.forward(batch=batch, device=self.device)
                logits: torch.Tensor = outputs.logits
                batch_preds:List[int] = torch.argmax(input=logits, dim=-1).cpu().numpy().tolist()
                preds.extend(batch_preds)

                ids.extend(batch["ids"])

                if "labels" in batch:
                    batch_labels:List[int] = batch["labels"].cpu().numpy().tolist()
                    labels.extend(batch_labels)

        if len(labels) != 0:
            results = evaluate(y_true=labels, y_pred=preds, num_labels=len(self.labels))
            if print_results:
                decoded_preds: np.ndarray = label_encoder.inverse_transform(y=np.array(preds).ravel())
                decoded_labels: np.ndarray = label_encoder.inverse_transform(y=np.array(labels).ravel())
                if self.params["optuna"] is None:
                    prediction_path = self.write_predictions(ids=ids, labels=decoded_preds, partition=partition, tag=tag)
                    self.score_official_predictions(prediction_path=prediction_path, partition=partition)

                print(f"\nEvaluation results on {partition} set:")
                print(
                    pd.DataFrame(
                        data=results["matrix"],
                        index=[f"true_{name}" for name in list(self.labels)],
                        columns=[f"pred_{name}" for name in list(self.labels)],
                    ).to_string()
                ) 
                print(f"Accuracy: {results['accuracy']:.4f}")
                print(f"F1-macro: {results['f1_macro']:.4f}")
                print(f"F1-weighted: {results['f1_weighted']:.4f}")
                print()

                sentences:List[str] = []
                for batch in dataloader:
                    input_ids:List[List[int]] = batch["input_ids"].cpu().numpy().tolist()
                    decoded_sentences:List[str]= self.model.decode(token_ids=input_ids)
                    sentences.extend(decoded_sentences)

                if partition == "test" or partition == "dev":
                    for id, sent, pred, true in zip(ids, sentences, decoded_preds, decoded_labels):
                        print(f"ID: {id} | Sentence: {sent} | Predicted: {pred} | True: {true}")         
        else:
            print(f"No labels found in the {partition} set. Skipping evaluation metrics.")
            results = None   

            if print_results:
                sentences:List[str] = []
                for batch in dataloader:
                    input_ids:List[List[int]] = batch["input_ids"].cpu().numpy().tolist()
                    decoded_sentences:List[str]= self.model.decode(token_ids=input_ids)
                    sentences.extend(decoded_sentences)
                
                preds = label_encoder.inverse_transform(y=np.array(preds).ravel())
                if self.params["optuna"] is None:
                    prediction_path = self.write_predictions(ids=ids, labels=preds, partition=partition, tag=tag)
                    self.score_official_predictions(prediction_path=prediction_path, partition=partition)

                for id, sent, pred in zip(ids, sentences, preds):
                    print(f"ID: {id} | Sentence: {sent} | Predicted: {pred}")
        return results

    def write_predictions(self, ids: List[str], labels: np.ndarray, partition: str, tag: Optional[str] = None) -> Path:
        results_dir = Path(str(self.params["results_dir"]))
        results_dir.mkdir(parents=True, exist_ok=True)

        stem = f"predictions_{partition}_{tag}" if tag else f"predictions_{partition}"
        output_path = results_dir / f"{stem}.csv"

        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["instance_id", "label"], lineterminator="\n")
            writer.writeheader()
            for instance_id, label in zip(ids, labels):
                writer.writerow({"instance_id": instance_id, "label": str(label)})

        print(f"Predictions written to: {output_path}")
        return output_path

    def score_official_predictions(self, prediction_path: Path, partition: str) -> None:
        reference_path = self.params["reference_path"]
        if reference_path is None:
            return

        project_root = Path(__file__).resolve().parents[3]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        from evaluation_functions import ScoringError, score_files

        output_dir = Path(str(self.params["results_dir"])) / f"{prediction_path.stem}_official_scores"
        try:
            report = score_files(
                reference_path=reference_path,
                prediction_path=prediction_path,
                output_dir=output_dir,
            )
        except ScoringError as exc:
            print(f"Official DiCo-NLI scoring skipped: {exc}")
            return

        payload = report.to_dict()
        print(f"\nOfficial DiCo-NLI metrics on {partition} set:")
        print(f"Weighted F1: {payload['weighted_f1']:.4f}")
        print(f"SoftCons: {payload['soft_cons']:.4f}")
        print(f"HardCons: {payload['hard_cons']:.4f}")
        print(f"Official score files written to: {output_dir}")
