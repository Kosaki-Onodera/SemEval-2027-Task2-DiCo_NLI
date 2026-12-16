import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


STARTER_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = STARTER_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation_functions import score_files
from src.trainer.helpers.data_reader import label_encoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average probabilities from multiple DiCo-NLI models."
    )
    parser.add_argument(
        "--model_paths",
        nargs="+",
        required=True,
        help="Full model directories. Their probabilities are averaged equally.",
    )
    parser.add_argument(
        "--model_bias_offsets",
        default="",
        help=(
            "Optional comma-separated NEGATIVE_OTHER logit offsets, one per "
            "model. Use this to undo an already-baked model bias."
        ),
    )
    parser.add_argument("--dev_path", required=True)
    parser.add_argument("--reference_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--compute_dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
    )
    parser.add_argument(
        "--biases",
        default="-1.5,-1.4,-1.3,-1.2,-1.1,-1.0,-0.9,-0.8,-0.7,-0.6,"
        "-0.5,-0.4,-0.3,-0.2,-0.1,0.0,0.1,0.2,0.3,0.4,0.5",
    )
    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_paths = [Path(path) for path in args.model_paths]
    assert model_paths, "At least one model path is required."

    offsets = []
    if args.model_bias_offsets.strip():
        offsets = [
            float(value)
            for value in args.model_bias_offsets.split(",")
        ]
        assert len(offsets) == len(model_paths), (
            "The number of model bias offsets must match model_paths."
        )
    else:
        offsets = [0.0] * len(model_paths)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.compute_dtype)

    dev = pd.read_csv(args.dev_path)
    required = {"instance_id", "text1", "text2"}
    missing = required - set(dev.columns)
    if missing:
        raise ValueError(
            "Missing dev columns: " + ", ".join(sorted(missing))
        )

    tokenizer = AutoTokenizer.from_pretrained(str(model_paths[0]))
    separator = tokenizer.sep_token or "[SEP]"
    texts = [
        f"{str(text1).strip()} {separator} {str(text2).strip()}"
        for text1, text2 in zip(dev["text1"], dev["text2"])
    ]
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
    )

    model_probabilities = []

    for index, (model_path, offset) in enumerate(
        zip(model_paths, offsets),
        start=1,
    ):
        print(
            f"Loading ensemble member {index}/{len(model_paths)}: {model_path} "
            f"(bias offset {offset:+.2f})",
            flush=True,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_path),
            num_labels=4,
            torch_dtype=dtype,
            local_files_only=True,
        )
        model.to(device)
        model.eval()

        member_logits = []

        with torch.inference_mode():
            for start in range(0, len(texts), args.batch_size):
                batch = {
                    name: tensor[start:start + args.batch_size].to(device)
                    for name, tensor in encoded.items()
                }
                logits = model(**batch).logits.float()
                if offset:
                    logits[:, 3] += offset
                member_logits.append(logits.cpu())

        member_logits = torch.cat(member_logits, dim=0)
        model_probabilities.append(
            torch.softmax(member_logits, dim=-1).numpy()
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ensemble_probabilities = np.mean(
        np.stack(model_probabilities, axis=0),
        axis=0,
    )
    np.save(output_dir / "ensemble_probabilities.npy", ensemble_probabilities)
    np.save(output_dir / "ensemble_logits.npy", np.log(np.clip(ensemble_probabilities, 1e-12, 1.0)))

    classes = [str(label) for label in label_encoder.classes_]
    negative_index = classes.index("NEGATIVE_OTHER")
    biases = [float(value) for value in args.biases.split(",")]
    results = []

    for bias in biases:
        log_probabilities = np.log(
            np.clip(ensemble_probabilities, 1e-12, 1.0)
        )
        log_probabilities[:, negative_index] += bias
        adjusted = np.exp(log_probabilities)
        predictions = np.argmax(adjusted, axis=1)
        predicted_labels = [classes[index] for index in predictions]

        tag = (
            f"{bias:+.2f}"
            .replace("+", "p")
            .replace("-", "m")
            .replace(".", "_")
        )
        prediction_path = (
            output_dir / f"predictions_bias_{tag}.csv"
        )
        pd.DataFrame(
            {
                "instance_id": dev["instance_id"],
                "label": predicted_labels,
            }
        ).to_csv(prediction_path, index=False)

        report = score_files(
            args.reference_path,
            prediction_path,
            write_outputs=False,
        )
        payload = report.to_dict()
        negative = payload["classification"]["per_label"]["NEGATIVE_OTHER"]
        results.append(
            {
                "bias": bias,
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

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "bias_results.csv", index=False)
    (output_dir / "bias_results.json").write_text(
        json.dumps(results, indent=2) + "\n",
        encoding="utf-8",
    )

    # F1-first selection. F1 ties are broken by the minimum official metric,
    # then HardCons, then the smaller absolute bias.
    best = max(
        results,
        key=lambda row: (
            row["weighted_f1"],
            min(
                row["weighted_f1"],
                row["soft_cons"],
                row["hard_cons"],
            ),
            row["hard_cons"],
            -abs(row["bias"]),
        ),
    )

    score_files(
        args.reference_path,
        best["prediction_path"],
        output_dir=output_dir / "best_scores",
    )

    summary = {
        "model_paths": [str(path) for path in model_paths],
        "model_bias_offsets": offsets,
        "ensemble_method": "equal average of four-class probabilities",
        "selected_bias": best["bias"],
        "selected_metrics": {
            "weighted_f1": best["weighted_f1"],
            "soft_cons": best["soft_cons"],
            "hard_cons": best["hard_cons"],
            "accuracy": best["accuracy"],
            "negative_precision": best["negative_precision"],
            "negative_recall": best["negative_recall"],
            "negative_f1": best["negative_f1"],
            "negative_predicted": best["negative_predicted"],
        },
    }
    (output_dir / "ensemble_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(results_df.to_string(index=False))
    print("\nSelected ensemble:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
