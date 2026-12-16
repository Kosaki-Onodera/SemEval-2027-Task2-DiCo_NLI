from typing import Union, Dict, Any, List, Iterable
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BatchEncoding, AutoConfig
from transformers.modeling_outputs import SequenceClassifierOutput
import torch
import torch.nn.functional as F
import numpy as np


class Model:
    def __init__(self, params: Dict[str, Union[str, int, float, bool]]) -> None:
        self.use_lora: bool = bool(params.get("use_lora", False))
        self.load_in_4bit: bool = bool(params.get("load_in_4bit", False))
        self.gradient_checkpointing: bool = bool(params.get("gradient_checkpointing", False))
        self.freeze_encoder: bool = bool(params.get("freeze_encoder", False))
        self.two_stage_head: bool = bool(params.get("two_stage_head", False))
        self.aux_gate_head: bool = bool(params.get("aux_gate_head", False))
        self.aux_gate_weight: float = float(params.get("aux_gate_weight", 0.2))
        self.gate_negative_class_weight: float = float(
            params.get("gate_negative_class_weight", 1.5)
        )
        self.compute_dtype = self._resolve_compute_dtype(str(params.get("compute_dtype", "float16")))
        class_weights = params.get("class_weights")
        self.class_weights = (
            torch.tensor([float(weight) for weight in class_weights], dtype=torch.float32)
            if class_weights is not None
            else None
        )

        self.config = AutoConfig.from_pretrained(
            pretrained_model_name_or_path=str(params["model_path"])
        )

        if params["dropout"] is not None:
            # https://huggingface.co/docs/transformers/model_doc/modernbert#transformers.ModernBertConfig.classifier_dropout
            # https://huggingface.co/docs/transformers/model_doc/t5#transformers.T5Config.classifier_dropout
            # https://huggingface.co/docs/transformers/model_doc/bart#transformers.BartConfig.classifier_dropout
            # https://huggingface.co/docs/transformers/model_doc/roberta#transformers.RobertaConfig.classifier_dropout
            # https://huggingface.co/docs/transformers/model_doc/bert#transformers.BertConfig.classifier_dropout
            if hasattr(self.config, "classifier_dropout"):
                self.config.classifier_dropout = float(params["dropout"])
            # https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/models/deberta_v2/modeling_deberta_v2.py#L1031
            elif hasattr(self.config, "pooler_dropout") and not hasattr(self.config, "cls_dropout"):
                self.config.cls_dropout = float(params["dropout"])
                self.config.problem_type = "single_label_classification"
            # https://huggingface.co/docs/transformers/model_doc/albert#transformers.AlbertConfig.classifier_dropout_prob
            elif hasattr(self.config, "classifier_dropout_prob"):
                self.config.classifier_dropout_prob = float(params["dropout"])
            else:
                # https://discuss.huggingface.co/t/classifier-dropout-for-decodermodel-forsequenceclassification-classes/113989
                # https://huggingface.co/docs/transformers/model_doc/gpt_neox#transformers.GPTNeoXConfig.classifier_dropout
                # GPT2, OPT
                print("Warning: classifier_dropout attribute not found in AutoConfig. Dropout will make no effect.")

        if self.aux_gate_head:
            self.config.num_labels = 6
        elif self.two_stage_head:
            self.config.num_labels = 5
        else:
            self.config.num_labels = int(params["num_labels"])
        if self.two_stage_head:
            self.config.two_stage_head = True
        if self.aux_gate_head:
            self.config.aux_gate_head = True

        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=str(params["tokenizer_path"])
        )

        model_kwargs: Dict[str, Any] = {
            "pretrained_model_name_or_path": str(params["model_path"]),
            "config": self.config,
        }
        if self.load_in_4bit:
            if not torch.cuda.is_available():
                raise RuntimeError("4-bit QLoRA requires a CUDA device.")
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = "auto"
            model_kwargs["torch_dtype"] = self.compute_dtype
        elif self.use_lora:
            # Keep trainable LoRA master weights in FP32 and use autocast in the
            # trainer. DeBERTa-v2-xxlarge is unstable when all weights are
            # converted directly to FP16.
            model_kwargs["torch_dtype"] = torch.float32
        else:
            # Full fine-tuning uses AdamW and GradScaler. Master weights and
            # gradients must stay FP32 even when autocast performs the forward
            # and backward computation in FP16. Some checkpoints, including
            # DeBERTa-v3-large, declare FP16 in their stored config.
            model_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForSequenceClassification.from_pretrained(**model_kwargs)

        if not self.use_lora and not self.load_in_4bit:
            # Defensive conversion for configs that still request a lower
            # precision despite the explicit loading dtype.
            self.model.float()
            parameter_dtype = next(self.model.parameters()).dtype
            if parameter_dtype != torch.float32:
                raise RuntimeError(
                    "Full fine-tuning requires FP32 master weights, "
                    f"but the model dtype is {parameter_dtype}."
                )
            print("Full fine-tuning parameter dtype: float32")

        if self.freeze_encoder:
            for parameter in self.model.parameters():
                parameter.requires_grad = False

            head_keywords = ("pooler", "classifier")
            trainable_head_names = []

            for name, parameter in self.model.named_parameters():
                if any(keyword in name for keyword in head_keywords):
                    parameter.requires_grad = True
                    trainable_head_names.append(name)

            if not trainable_head_names:
                raise RuntimeError(
                    "freeze_encoder=True but no pooler or classifier "
                    "parameters were found."
                )

            print(
                "Encoder frozen. Trainable head parameters: "
                f"{len(trainable_head_names)}"
            )

        # For pythia
        if not self.tokenizer.pad_token:
            print("No padding token detected. Expanding tokenizer and setting padding token to [PAD].")
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            self.model.resize_token_embeddings(len(self.tokenizer))
            self.model.config.pad_token_id = self.tokenizer.pad_token_id

        if self.use_lora:
            self.model = self._attach_lora(params)
        elif self.gradient_checkpointing and not self.freeze_encoder:
            if hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = False
            self.model.gradient_checkpointing_enable()
            print("Gradient checkpointing enabled for full fine-tuning.")

        self._last_features: torch.Tensor | None = None
        self._classifier_module = None
        for name, module in self.model.named_modules():
            if name.endswith("classifier"):
                self._classifier_module = module
        if self._classifier_module is None and float(params.get("scl_weight", 0.0)) > 0:
            raise RuntimeError("SCL requires a classifier module to capture pooled features.")
        if self._classifier_module is not None:
            self._classifier_module.register_forward_hook(self._capture_classifier_input)

        self.emb_size: int = self.model.config.hidden_size
        # self.model.config.max_position_embeddings
        self.max_length: int = int(params["max_length"])

    def _attach_lora(self, params: Dict[str, Union[str, int, float, bool]]):
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training

        if self.load_in_4bit:
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=self.gradient_checkpointing,
            )

        adapter_path = params.get("adapter_path")
        if adapter_path:
            print(f"Loading existing LoRA adapter from: {adapter_path}")
            self.model = PeftModel.from_pretrained(
                self.model,
                str(adapter_path),
                is_trainable=bool(params.get("do_train", False)),
            )
        else:
            target_modules = [
                module.strip()
                for module in str(params.get("lora_target_modules", "query_proj,value_proj")).split(",")
                if module.strip()
            ]
            if not target_modules:
                raise ValueError("--lora_target_modules must contain at least one module name.")

            lora_config = LoraConfig(
                task_type=TaskType.SEQ_CLS,
                r=int(params.get("lora_r", 16)),
                lora_alpha=int(params.get("lora_alpha", 32)),
                lora_dropout=float(params.get("lora_dropout", 0.05)),
                target_modules=target_modules,
                # DeBERTa-v2 creates a random task-specific pooler when loading
                # the base masked-LM checkpoint. It must stay trainable together
                # with the classifier instead of remaining a frozen random layer.
                modules_to_save=["classifier", "pooler"],
                bias="none",
            )
            self.model = get_peft_model(self.model, lora_config)

        if self.gradient_checkpointing:
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
            self.model.gradient_checkpointing_enable()

        self.model.print_trainable_parameters()
        return self.model

    def _capture_classifier_input(self, module, inputs, output) -> None:
        if inputs and isinstance(inputs[0], torch.Tensor):
            self._last_features = inputs[0]

    def classifier_features(self) -> torch.Tensor:
        if self._last_features is None:
            raise RuntimeError("Classifier features are unavailable before a forward pass.")
        return self._last_features

    @staticmethod
    def _resolve_compute_dtype(name: str) -> torch.dtype:
        dtypes = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if name not in dtypes:
            raise ValueError(f"Unsupported compute dtype: {name}")
        return dtypes[name]

    def forward(self, batch: Dict[str, torch.Tensor], device: torch.device) -> SequenceClassifierOutput:
        inputs: Dict[str, torch.Tensor] = {
            "input_ids": batch["input_ids"].to(device=device),
            "attention_mask": batch["attention_mask"].to(device=device),
        }
        
        if "token_type_ids" in batch:
            inputs["token_type_ids"] = batch["token_type_ids"].to(device=device)

        labels = None
        if "labels" in batch:
            labels = batch["labels"].to(device=device)
            if self.class_weights is None:
                inputs["labels"] = labels

        outputs: SequenceClassifierOutput = self.model(**inputs)

        if self.aux_gate_head:
            main_logits = outputs.logits[:, :4]

            if labels is None:
                return SequenceClassifierOutput(logits=main_logits)

            flat_labels = labels.view(-1)
            main_loss = F.cross_entropy(
                main_logits,
                flat_labels,
                weight=(
                    self.class_weights.to(device=main_logits.device)
                    if self.class_weights is not None
                    else None
                ),
            )
            gate_logits = outputs.logits[:, 4:6]
            gate_labels = (flat_labels != 3).long()
            gate_loss = F.cross_entropy(
                gate_logits,
                gate_labels,
                weight=torch.tensor(
                    [
                        self.gate_negative_class_weight,
                        1.0,
                    ],
                    dtype=gate_logits.dtype,
                    device=gate_logits.device,
                ),
            )

            return SequenceClassifierOutput(
                loss=main_loss + self.aux_gate_weight * gate_loss,
                logits=main_logits,
            )

        if labels is not None and self.two_stage_head:
            flat_labels = labels.view(-1)
            gate_labels = (flat_labels != 3).long()
            gate_logits = outputs.logits[:, :2]
            relation_logits = outputs.logits[:, 2:5]
            gate_loss = F.cross_entropy(
                gate_logits,
                gate_labels,
                weight=torch.tensor(
                    [
                        self.gate_negative_class_weight,
                        1.0,
                    ],
                    dtype=gate_logits.dtype,
                    device=gate_logits.device,
                ),
            )

            reversible_mask = flat_labels != 3
            if reversible_mask.any():
                relation_loss = F.cross_entropy(
                    relation_logits[reversible_mask],
                    flat_labels[reversible_mask],
                )
            else:
                relation_loss = gate_logits.sum() * 0.0

            loss = gate_loss + relation_loss
            gate_log_probs = F.log_softmax(gate_logits.float(), dim=-1)
            relation_log_probs = F.log_softmax(
                relation_logits.float(),
                dim=-1,
            )
            mapped_log_probs = torch.empty(
                (flat_labels.shape[0], 4),
                dtype=torch.float32,
                device=gate_logits.device,
            )
            mapped_log_probs[:, :3] = (
                relation_log_probs
                + gate_log_probs[:, 1:2]
            )
            mapped_log_probs[:, 3] = gate_log_probs[:, 0]

            return SequenceClassifierOutput(
                loss=loss,
                logits=mapped_log_probs,
            )

        if labels is not None and self.class_weights is not None:
            loss = F.cross_entropy(
                outputs.logits.view(-1, int(self.config.num_labels)),
                labels.view(-1),
                weight=self.class_weights.to(device=outputs.logits.device),
            )
            return SequenceClassifierOutput(loss=loss, logits=outputs.logits)

        return outputs

    def tokenize(self, data: np.ndarray) -> dict[str, Any]:
        texts_first, texts_second = zip(*data)
        texts_first: np.ndarray
        texts_second: np.ndarray

        separator: str = self.tokenizer.sep_token or "[SEP]"
        combined_texts: List[str] = [
            f"{first} {separator} {second}"
            for first, second in zip(texts_first, texts_second)
        ]

        encs: BatchEncoding = self.tokenizer(
            combined_texts,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
            max_length=self.max_length,
        )

        return encs.data
    
    def to(self, device: torch.device) -> None:
        if not self.load_in_4bit:
            self.model.to(device=device)

    def parameters(self) -> Iterable[torch.nn.Parameter]:
        return self.model.parameters()

    def train(self) -> None:
        self.model.train()

    def eval(self) -> None:
        self.model.eval()

    def decode(self, token_ids: List[List[int]]) -> List[str]:
        decoded_outputs:List[str] = self.tokenizer.batch_decode(sequences=token_ids, skip_special_tokens=False)
        return [text.replace(self.tokenizer.pad_token, "") for text in decoded_outputs]

    def save(self, path: str) -> None:
        self.model.save_pretrained(save_directory=path)
        self.tokenizer.save_pretrained(save_directory=path)
