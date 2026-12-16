from typing import Union, Dict
import argparse
from src.trainer.trainer import Trainer
import os
import torch
import optuna
import gc
from optuna.trial import *

def objective(trial: optuna.trial.Trial, params: Dict[str, Union[str, int, float, bool, None]]):
    params["batch_size"] = trial.suggest_int(name="batch_size", low=1, high=64, step=1)
    params["num_epochs"] = trial.suggest_int(name="num_epochs", low=1, high=10, step=1)
    params["lr"] = trial.suggest_categorical(name="lr", choices=[1e-6, 5e-6, 8e-6, 9e-6, 1e-5, 1.5e-5, 2e-5, 2.5e-5, 3e-5, 4e-5, 5e-5, 8e-5, 1e-4])
    params["wd"] = trial.suggest_categorical(name="wd", choices=[1e-6, 5e-6, 8e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1])
    params["dropout"] = trial.suggest_float(name="dropout", low=0.0, high=0.5, step=0.1)
    params["warmup_pcrt"] = trial.suggest_float(name="warmup_pcrt", low=0.01, high=0.1, step=0.01)
    params["optuna"] = trial
    params: Dict[str, Union[str, int, float, bool, optuna.trial.Trial, None]]
    
    trainer = Trainer(params=params)
    score = trainer.evaluation_loop(partition="dev", print_results=False)["f1_weighted"]
    gc.collect()
    torch.cuda.empty_cache()
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="main", description="Assessing Logical Coherence of LLMs via Fine-Grained NLI")
    
    parser.add_argument("--model_path", type=str, help="A path to a directory containing model weights saved using save_pretrained() method or a model id of a pretrained model hosted inside a model repo on huggingface.co.", required=True)
    parser.add_argument("--tokenizer_path", type=str, help="A path to a directory containing vocabulary files required by the tokenizer saved using the save_pretrained() method or a the model id of a predefined tokenizer hosted inside a model repo on huggingface.co.", required=True)
    
    parser.add_argument("--do_train", action=argparse.BooleanOptionalAction, help="Whether to perform training.", required=True)
    parser.add_argument("--train_path", type=str, help="Path to the training dataset.")
    parser.add_argument("--train_reference_path", type=str, help="Reference CSV with reverse_pair_id, required for paired consistency training.")
    parser.add_argument(
        "--force_paired_dataset",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use reversal-pair grouped training data even when pair loss is disabled.",
    )
    parser.add_argument("--do_dev", action=argparse.BooleanOptionalAction, help="Whether to evaluate on a development dataset.", required=True)
    parser.add_argument("--dev_path", type=str, help="Path to the development dataset.")
    parser.add_argument("--do_test", action=argparse.BooleanOptionalAction, help="Whether to perform testing.", required=True)
    parser.add_argument("--test_path", type=str, help="Path to the testing dataset.")

    parser.add_argument("--seed", type=int, help="Random seed for reproducibility.", required=True)
    parser.add_argument("--max_length", type=int, help="Maximum length to use by one of the truncation/padding parameters.", required=True)
    parser.add_argument("--dropout", type=float, help="Dropout rate (between 0 and 0.5).")
    parser.add_argument("--warmup_pcrt", type=float, help="Percentage of training steps to perform linear learning rate warmup for (between 0 and 0.1 and a step of 0.01).")
    parser.add_argument("--lr", type=float, help="Learning rate for the optimizer ([1e-6, 5e-6, 8e-6, 9e-6, 1e-5, 1.5e-5, 2e-5, 2.5e-5, 3e-5, 4e-5, 5e-5, 8e-5, 1e-4]).")
    parser.add_argument("--batch_size", type=int, help="Micro-batch size for training and evaluation (between 1 and 64).")
    parser.add_argument("--wd", type=float, help="Weight decay for the optimizer. ([1e-6, 5e-6, 8e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1])")
    parser.add_argument("--num_epochs", type=int, help="Number of training epochs (between 1 and 10).")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="Number of micro-batches accumulated into one optimizer step.")
    parser.add_argument("--negative_sampling_ratio", type=float, default=0.0, help="Target NEGATIVE_OTHER sampling ratio in each epoch. Set 0 to disable oversampling.")
    parser.add_argument("--ce_weight", type=float, default=1.0, help="Cross-entropy loss weight. Set 0 for SCL-only training.")
    parser.add_argument("--log_every_steps", type=int, default=50, help="Print explicit training progress every N micro-batches.")
    parser.add_argument("--negative_class_weight", type=float, default=1.0, help="Cross-entropy loss weight for NEGATIVE_OTHER.")
    parser.add_argument("--rdrop_alpha", type=float, default=0.0, help="R-Drop symmetric KL loss weight. Set 0 to disable R-Drop.")
    parser.add_argument("--scl_weight", type=float, default=0.0, help="Supervised contrastive loss weight. Set 0 to disable SCL.")
    parser.add_argument("--pair_scl_weight", type=float, default=0.0, help="Pair-aware reversal contrastive loss weight.")
    parser.add_argument("--two_stage_head", action=argparse.BooleanOptionalAction, default=False, help="Use a reversible/NEGATIVE gate plus a three-way relation head.")
    parser.add_argument("--aux_gate_head", action=argparse.BooleanOptionalAction, default=False, help="Add an auxiliary reversible/NEGATIVE gate while retaining four-class inference.")
    parser.add_argument("--aux_gate_weight", type=float, default=0.2, help="Auxiliary gate loss weight.")
    parser.add_argument("--gate_negative_class_weight", type=float, default=1.5, help="Gate loss weight for NEGATIVE_OTHER.")
    parser.add_argument("--scl_temperature", type=float, default=0.07, help="Temperature for supervised contrastive loss.")
    parser.add_argument("--scl_queue_size", type=int, default=512, help="Maximum number of detached representations in the SCL queue.")
    parser.add_argument("--scl_min_queue_size", type=int, default=64, help="Minimum queue size before SCL is applied.")
    parser.add_argument("--scl_per_class_queue_size", type=int, default=128, help="Maximum SCL queue size for each label.")
    parser.add_argument("--scl_initial_per_class", type=int, default=32, help="Number of current-model representations used to prefill each class queue at epoch start.")
    parser.add_argument("--pair_consistency_weight", type=float, default=0.0, help="Reversal-consistency KL weight for paired second-stage training.")
    parser.add_argument("--pair_consistency_margin", type=float, default=0.0, help="Only penalize pair JSD above this margin.")
    parser.add_argument("--negative_mass_penalty_weight", type=float, default=0.0, help="Penalty weight for NEGATIVE_OTHER probability on reversible pairs.")
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=False, help="Wrap the classification model with a PEFT LoRA adapter.")
    parser.add_argument("--load_in_4bit", action=argparse.BooleanOptionalAction, default=False, help="Load the base model in 4-bit NF4 for QLoRA training.")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA scaling alpha.")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="Dropout applied to LoRA layers.")
    parser.add_argument("--lora_target_modules", type=str, default="query_proj,value_proj", help="Comma-separated LoRA target module names.")
    parser.add_argument("--adapter_path", type=str, help="Optional existing PEFT adapter directory to load for training or inference.")
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=False, help="Trade compute for lower activation memory.")
    parser.add_argument("--freeze_encoder", action=argparse.BooleanOptionalAction, default=False, help="Freeze encoder parameters and train only pooler and classifier.")
    parser.add_argument("--compute_dtype", choices=["float16", "bfloat16", "float32"], default="float16", help="Compute dtype for model loading and 4-bit activations.")
    parser.add_argument("--use_amp", action=argparse.BooleanOptionalAction, default=False, help="Enable CUDA autocast for full fine-tuning. LoRA enables autocast automatically.")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True, help="Enable deterministic PyTorch algorithms. Disabled automatically for 4-bit models.")

    parser.add_argument("--is_optuna_trial", action=argparse.BooleanOptionalAction, help="Whether this run is an Optuna hyperparameter optimization trial.", required=True)
    parser.add_argument("--study_name", type=str, help="Optuna study name")
    parser.add_argument("--storage_name", type=str, help="Optuna storage name")
    parser.add_argument("--n_trials", type=int, help="Optuna number of trials")
    
    parser.add_argument("--save_path", type=str, help="Path to save the trained model.")
    parser.add_argument("--save_each_epoch", action=argparse.BooleanOptionalAction, default=False, help="Save a full-model checkpoint after each epoch.")
    parser.add_argument("--epoch_to_stop", type=int, help="Epoch number to stop training in case intermediate saving is desired.")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory where timestamped prediction CSV files will be written.")
    parser.add_argument("--reference_path", type=str, help="Optional hidden reference CSV for official DiCo-NLI scoring.")

    args = parser.parse_args()

    if not args.do_train and not args.do_test:
        raise Exception("At least one of --do_train or --do_test must be True.")
    
    if args.do_train:
        assert args.train_path is not None and os.path.isfile(path=args.train_path), "A valid --train_path must be specified when --do_train is True."
        if not args.is_optuna_trial:
            assert all(arg is not None for arg in [args.dropout, args.warmup_pcrt, args.lr, args.batch_size, args.wd, args.num_epochs]), "When --do_train is True, --dropout, --warmup_pcrt, --lr, --batch_size, --wd and --num_epochs must be specified."
            assert 0 <= args.dropout <= 0.5, "--dropout must be between 0 and 0.5."
            assert 0 <= args.warmup_pcrt <= 0.1, "--warmup_pcrt must be between 0 and 0.1."
            assert args.lr in [1e-6, 5e-6, 8e-6, 9e-6, 1e-5, 1.5e-5, 2e-5, 2.5e-5, 3e-5, 4e-5, 5e-5, 8e-5, 1e-4], "Learning rate must be one of the following: [1e-6, 5e-6, 8e-6, 9e-6, 1e-5, 1.5e-5, 2e-5, 2.5e-5, 3e-5, 4e-5, 5e-5, 8e-5, 1e-4]"
            assert args.wd in [1e-6, 5e-6, 8e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1], "Weight decay must be one of the following: [1e-6, 5e-6, 8e-6, 1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]"
            assert 1 <= args.num_epochs <= 10, "--num_epochs must be between 1 and 10."
            assert 1 <= args.batch_size <= 64, "--batch_size must be between 1 and 64."
        if args.do_dev:
            assert args.dev_path is not None and os.path.isfile(path=args.dev_path), "A valid --dev_path must be specified when --do_dev is True."

    if args.do_dev and not args.do_train:
        raise Exception("--do_dev can only be True if --do_train is also True.")
    
    if args.do_test:
        assert args.test_path is not None and os.path.isfile(path=args.test_path), "A valid --test_path must be specified when --do_test is True."
        assert 1 <= args.batch_size <= 64, "--batch_size must be between 1 and 64."

    assert args.gradient_accumulation_steps >= 1, "--gradient_accumulation_steps must be at least 1."
    assert 0 <= args.negative_sampling_ratio < 1, "--negative_sampling_ratio must be in [0, 1)."
    assert args.ce_weight >= 0, "--ce_weight must be non-negative."
    assert args.log_every_steps >= 1, "--log_every_steps must be at least 1."
    assert args.negative_class_weight > 0, "--negative_class_weight must be positive."
    assert args.rdrop_alpha >= 0, "--rdrop_alpha must be non-negative."
    assert args.scl_weight >= 0, "--scl_weight must be non-negative."
    assert args.pair_scl_weight >= 0, "--pair_scl_weight must be non-negative."
    assert args.aux_gate_weight > 0, "--aux_gate_weight must be positive."
    assert args.gate_negative_class_weight > 0, "--gate_negative_class_weight must be positive."
    assert args.scl_temperature > 0, "--scl_temperature must be positive."
    assert args.scl_queue_size >= 2, "--scl_queue_size must be at least 2."
    assert 2 <= args.scl_min_queue_size <= args.scl_queue_size, "--scl_min_queue_size must be between 2 and --scl_queue_size."
    assert args.scl_per_class_queue_size >= 2, "--scl_per_class_queue_size must be at least 2."
    assert 1 <= args.scl_initial_per_class <= args.scl_per_class_queue_size, "--scl_initial_per_class must be between 1 and --scl_per_class_queue_size."
    assert args.pair_consistency_weight >= 0, "--pair_consistency_weight must be non-negative."
    assert args.pair_consistency_margin >= 0, "--pair_consistency_margin must be non-negative."
    assert args.negative_mass_penalty_weight >= 0, "--negative_mass_penalty_weight must be non-negative."
    assert not (args.rdrop_alpha > 0 and args.scl_weight > 0), "Do not enable R-Drop and SCL in the same controlled experiment."
    assert args.pair_consistency_weight == 0 or args.do_train, "--pair_consistency_weight requires --do_train."
    needs_train_reference = (
        args.pair_consistency_weight > 0
        or args.force_paired_dataset
    )
    assert not needs_train_reference or args.train_reference_path is not None, "--train_reference_path is required for pair-grouped training."
    assert not needs_train_reference or os.path.isfile(args.train_reference_path), "--train_reference_path must be a valid file."
    assert args.lora_r > 0, "--lora_r must be positive."
    assert args.lora_alpha > 0, "--lora_alpha must be positive."
    assert 0 <= args.lora_dropout <= 1, "--lora_dropout must be between 0 and 1."
    assert 0 < args.warmup_pcrt <= 0.1 if args.warmup_pcrt is not None else True, "--warmup_pcrt must be greater than 0 and no more than 0.1."
    assert args.adapter_path is None or args.use_lora, "--adapter_path requires --use_lora."
    assert not args.load_in_4bit or args.use_lora, "--load_in_4bit is intended for QLoRA and requires --use_lora."
    assert not (args.freeze_encoder and args.use_lora), "--freeze_encoder and --use_lora cannot be enabled together."
    assert not (args.two_stage_head and args.aux_gate_head), "--two_stage_head and --aux_gate_head cannot be enabled together."
    
    if any(arg is not None for arg in [args.num_epochs, args.lr, args.wd, args.warmup_pcrt]):
        assert args.do_train, "Some hyperparameters were set but training is disabled"  

    if args.is_optuna_trial:
        assert args.do_train and args.do_dev, "When --is_optuna_trial is True, both --do_train and --do_dev must be True."
        assert all(arg is None for arg in [args.dropout, args.warmup_pcrt, args.lr, args.batch_size, args.wd, args.num_epochs]), "When --is_optuna_trial is True, --dropout, --warmup_pcrt, --lr, --batch_size, --wd and --num_epochs must not be specified."
        assert args.save_path is None, "--save_path must not be specified when --is_optuna_trial is True."
        assert args.epoch_to_stop is None, "--epoch_to_stop must not be specified when --is_optuna_trial is True."
        assert not args.do_test, "--do_test must not be specified when --is_optuna_trial is True."
        assert args.test_path is None, "--test_path must not be specified when --is_optuna_trial is True."
        assert args.study_name is not None, "--study_name must be specified when --is_optuna_trial is True."
        assert args.storage_name is not None, "--storage_name must be specified when --is_optuna_trial is True."
        assert args.n_trials is not None and args.n_trials > 0, "--n_trials must be a positive integer when --is_optuna_trial is True."
    
    if args.study_name is not None or args.storage_name is not None or args.n_trials is not None:
        assert args.is_optuna_trial, "--study_name, --storage_name and --n_trials can only be set if --is_optuna_trial is True."
    if args.save_path is not None:
        assert os.path.isdir(s=os.path.dirname(p=args.save_path)), "--save_path must be a valid path to a directory."
        assert not args.is_optuna_trial, "--save_path must not be set when --is_optuna_trial is True."
        assert args.do_train, "--save_path can only be set if --do_train is True."  
    assert not args.save_each_epoch or args.save_path is not None, "--save_each_epoch requires --save_path."
    if args.epoch_to_stop is not None:
        assert 1 <= args.epoch_to_stop <= args.num_epochs, "--epoch_to_stop must be between 1 and num_epochs."
        assert not args.is_optuna_trial, "--epoch_to_stop not be set when --is_optuna_trial is True."
        assert args.do_train, "--epoch_to_stop can only be set if --do_train is True."  

    params: Dict[str, Union[str, int, float, bool, None]] = {
        "model_path": args.model_path,
        "tokenizer_path": args.tokenizer_path,
        "do_train": args.do_train,
        "train_path": args.train_path,
        "train_reference_path": args.train_reference_path,
        "force_paired_dataset": args.force_paired_dataset,
        "do_dev": args.do_dev,
        "dev_path": args.dev_path,
        "do_test": args.do_test,
        "test_path": args.test_path,
        "seed": args.seed,
        "dropout": args.dropout,
        "warmup_pcrt": args.warmup_pcrt,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "wd": args.wd,
        "num_epochs": args.num_epochs,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "negative_sampling_ratio": args.negative_sampling_ratio,
        "ce_weight": args.ce_weight,
        "log_every_steps": args.log_every_steps,
        "negative_class_weight": args.negative_class_weight,
        "rdrop_alpha": args.rdrop_alpha,
        "scl_weight": args.scl_weight,
        "pair_scl_weight": args.pair_scl_weight,
        "two_stage_head": args.two_stage_head,
        "aux_gate_head": args.aux_gate_head,
        "aux_gate_weight": args.aux_gate_weight,
        "gate_negative_class_weight": args.gate_negative_class_weight,
        "scl_temperature": args.scl_temperature,
        "scl_queue_size": args.scl_queue_size,
        "scl_min_queue_size": args.scl_min_queue_size,
        "scl_per_class_queue_size": args.scl_per_class_queue_size,
        "scl_initial_per_class": args.scl_initial_per_class,
        "pair_consistency_weight": args.pair_consistency_weight,
        "pair_consistency_margin": args.pair_consistency_margin,
        "negative_mass_penalty_weight": args.negative_mass_penalty_weight,
        "use_lora": args.use_lora,
        "load_in_4bit": args.load_in_4bit,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_target_modules": args.lora_target_modules,
        "adapter_path": args.adapter_path,
        "gradient_checkpointing": args.gradient_checkpointing,
        "freeze_encoder": args.freeze_encoder,
        "compute_dtype": args.compute_dtype,
        "use_amp": args.use_amp,
        "deterministic": args.deterministic,
        "save_path": args.save_path,
        "save_each_epoch": args.save_each_epoch,
        "epoch_to_stop": args.epoch_to_stop,
        "results_dir": args.results_dir,
        "reference_path": args.reference_path,
        "max_length": args.max_length,
    }
    
    if args.is_optuna_trial:
        func = lambda trial: objective(trial=trial, params=params)
        study = optuna.create_study(study_name=args.study_name, storage=args.storage_name, direction="maximize", load_if_exists=False)
        # study = optuna.load_study(study_name=args.study_name, storage=args.storage_name)
        study.optimize(func=func, n_trials=args.n_trials, gc_after_trial=True)

        pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
        complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

        print("Study statistics: ")
        print("Number of finished trials: ", len(study.trials))
        print("Number of pruned trials: ", len(pruned_trials))
        print("Number of complete trials: ", len(complete_trials))

        print("Best trial:")
        trial = study.best_trial

        print("Value: ", trial.value)

        print("Params:")
        for key, value in trial.params.items():
            print("{}: {}".format(key, value))
    else:
        params["optuna"] = None
        Trainer(params=params)
