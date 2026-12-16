from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FINAL_DATA = ROOT / "final_data"
BACKUP_DIR = FINAL_DATA / "backups" / "original_20261126"
AUX_DIR = FINAL_DATA / "negative_subtype_aux"

SPLITS = {
    "train": {
        "participant": (
            FINAL_DATA
            / "train"
            / "dico_nli_train_track1_participant_labeled.csv"
        ),
        "reference": (
            FINAL_DATA
            / "train"
            / "dico_nli_train_track1_reference.csv"
        ),
    },
    "dev": {
        "participant": (
            FINAL_DATA
            / "dev"
            / "dico_nli_dev_track1_participant_labeled.csv"
        ),
        "reference": (
            FINAL_DATA
            / "dev"
            / "dico_nli_dev_track1_reference.csv"
        ),
    },
}

CONFLICT = "冲突或相反"
SIMILAR = "相近但不等价"
UNRELATED = "无关"
SUBTYPE_TO_ID = {
    CONFLICT: 0,
    SIMILAR: 1,
    UNRELATED: 2,
}

NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "twenty": 20,
    "hundred": 100,
    "thousand": 1000,
}

NEGATIONS = {
    "no",
    "not",
    "never",
    "without",
    "none",
    "cannot",
    "can't",
    "isn't",
    "aren't",
    "doesn't",
    "don't",
}

OPPOSITE_PAIRS = [
    ("on", "under"),
    ("on", "off"),
    ("over", "under"),
    ("above", "below"),
    ("in", "out"),
    ("inside", "outside"),
    ("to", "from"),
    ("before", "after"),
    ("front", "rear"),
    ("north", "south"),
    ("northern", "southern"),
    ("east", "west"),
    ("eastern", "western"),
    ("left", "right"),
    ("up", "down"),
    ("near", "far"),
    ("with", "without"),
    ("against", "support"),
    ("against", "for"),
    ("rise", "fall"),
    ("increase", "decrease"),
    ("open", "closed"),
    ("dead", "alive"),
    ("dead", "survive"),
    ("dies", "survives"),
    ("win", "loss"),
    ("won", "lost"),
    ("victory", "defeat"),
    ("peace", "war"),
    ("legal", "illegal"),
    ("legitimate", "illegitimate"),
]

STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "in",
    "on",
    "at",
    "to",
    "from",
    "for",
    "with",
    "by",
    "and",
    "or",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "this",
    "that",
    "these",
    "those",
    "his",
    "her",
    "their",
    "its",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", normalize(text))


def content_tokens(text: str) -> set[str]:
    return {
        token
        for token in word_tokens(text)
        if token not in STOPWORDS and token not in {"'", "s"}
    }


def numeric_values(text: str) -> set[int]:
    values = {
        int(value)
        for value in re.findall(r"\b\d+\b", normalize(text))
    }
    for token in word_tokens(text):
        if token in NUMBER_WORDS:
            values.add(NUMBER_WORDS[token])
    return values


def contains_opposite_pair(
    first_tokens: set[str],
    second_tokens: set[str],
) -> bool:
    for left, right in OPPOSITE_PAIRS:
        if (
            left in first_tokens and right in second_tokens
        ) or (
            right in first_tokens and left in second_tokens
        ):
            return True
    return False


def classify_pair(text1: str, text2: str) -> dict[str, object]:
    first = normalize(text1)
    second = normalize(text2)

    char_similarity = difflib.SequenceMatcher(
        None,
        first,
        second,
    ).ratio()

    first_words = set(word_tokens(text1))
    second_words = set(word_tokens(text2))
    first_content = content_tokens(text1)
    second_content = content_tokens(text2)
    union = first_content | second_content
    content_overlap = (
        len(first_content & second_content) / len(union)
        if union
        else 0.0
    )

    first_numbers = numeric_values(text1)
    second_numbers = numeric_values(text2)
    number_conflict = bool(
        first_numbers
        and second_numbers
        and first_numbers != second_numbers
    )
    negation_conflict = bool(
        (first_words & NEGATIONS)
        ^ (second_words & NEGATIONS)
    )
    opposite_conflict = contains_opposite_pair(
        first_words,
        second_words,
    )

    reason_parts = []
    confidence = "medium"

    if number_conflict:
        subtype = CONFLICT
        reason_parts.append("different_numbers")
        confidence = "high"
    elif negation_conflict:
        subtype = CONFLICT
        reason_parts.append("one_side_negated")
        confidence = "high"
    elif opposite_conflict:
        subtype = CONFLICT
        reason_parts.append("opposite_direction_or_relation")
        confidence = "high"
    elif char_similarity >= 0.50 or content_overlap >= 0.34:
        subtype = SIMILAR
        reason_parts.append("lexical_or_character_overlap")
        confidence = "high" if char_similarity >= 0.70 else "medium"
    elif char_similarity <= 0.20 and content_overlap <= 0.10:
        subtype = UNRELATED
        reason_parts.append("low_text_and_content_overlap")
        confidence = "high"
    else:
        subtype = UNRELATED
        reason_parts.append("weak_boundary_low_overlap")
        confidence = "low"

    needs_review = confidence == "low"

    return {
        "negative_subtype": subtype,
        "negative_subtype_id": SUBTYPE_TO_ID[subtype],
        "subtype_confidence": confidence,
        "subtype_similarity": round(char_similarity, 6),
        "content_overlap": round(content_overlap, 6),
        "subtype_reason": ";".join(reason_parts),
        "needs_review": "yes" if needs_review else "no",
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def backup_original_files() -> list[dict[str, str]]:
    records = []
    for split, files in SPLITS.items():
        split_backup = BACKUP_DIR / split
        split_backup.mkdir(parents=True, exist_ok=True)

        for kind, source_path in files.items():
            target_path = split_backup / source_path.name
            shutil.copy2(source_path, target_path)
            source_hash = file_sha256(source_path)
            target_hash = file_sha256(target_path)
            assert source_hash == target_hash
            records.append(
                {
                    "split": split,
                    "kind": kind,
                    "source": str(source_path),
                    "backup": str(target_path),
                    "sha256": source_hash,
                }
            )
    return records


def annotate_file(source_path: Path, output_path: Path) -> dict[str, object]:
    with source_path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)
        original_fields = list(reader.fieldnames or [])
        rows = list(reader)

    extra_fields = [
        "negative_subtype",
        "negative_subtype_id",
        "subtype_confidence",
        "subtype_similarity",
        "content_overlap",
        "subtype_reason",
        "needs_review",
    ]
    output_fields = original_fields + [
        field for field in extra_fields
        if field not in original_fields
    ]

    counts = Counter()
    review_count = 0
    negative_rows = []

    for row in rows:
        if str(row["label"]) != "NEGATIVE_OTHER":
            for field in extra_fields:
                row[field] = ""
            continue

        annotation = classify_pair(
            row["text1"],
            row["text2"],
        )
        row.update(annotation)
        counts[str(annotation["negative_subtype"])] += 1
        review_count += annotation["needs_review"] == "yes"
        negative_rows.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=output_fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    negative_output = (
        output_path.parent
        / f"{source_path.stem}_negative_only.csv"
    )
    with negative_output.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=output_fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(negative_rows)

    review_output = (
        output_path.parent
        / f"{source_path.stem}_needs_review.csv"
    )
    review_rows = [
        row for row in negative_rows
        if row["needs_review"] == "yes"
    ]
    with review_output.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=output_fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(review_rows)

    return {
        "source": str(source_path),
        "annotated_output": str(output_path),
        "negative_only_output": str(negative_output),
        "review_output": str(review_output),
        "total_rows": len(rows),
        "negative_rows": len(negative_rows),
        "subtype_counts": dict(sorted(counts.items())),
        "needs_review": review_count,
    }


def main() -> None:
    backup_records = backup_original_files()
    AUX_DIR.mkdir(parents=True, exist_ok=True)

    outputs = []
    for split, files in SPLITS.items():
        for kind, source_path in files.items():
            output_name = (
                source_path.stem + "_with_negative_subtype.csv"
            )
            result = annotate_file(
                source_path=source_path,
                output_path=AUX_DIR / split / output_name,
            )
            result["split"] = split
            result["kind"] = kind
            outputs.append(result)

    manifest = {
        "annotation_version": "coarse_rule_v1",
        "labels": [CONFLICT, SIMILAR, UNRELATED],
        "label_to_id": SUBTYPE_TO_ID,
        "annotation_status": (
            "accepted_weak_labels_without_manual_review"
        ),
        "official_label_unchanged": "NEGATIVE_OTHER",
        "training_warning": (
            "The user accepted coarse_rule_v1 as auxiliary weak labels. "
            "needs_review is retained for provenance but is not a "
            "blocking flag."
        ),
        "backups": backup_records,
        "outputs": outputs,
    }

    (AUX_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (AUX_DIR / "annotation_guide.md").write_text(
        """# NEGATIVE_OTHER coarse subtype annotation

Official labels are not modified. Every row keeps its original
`label=NEGATIVE_OTHER` value. The subtype is auxiliary supervision only.

## Labels

- `冲突或相反`: the phrases express incompatible facts, directions,
  quantities, negation, or another clear conflict.
- `相近但不等价`: the phrases are related enough to share context or
  entities, but one cannot be substituted for the other.
- `无关`: the two phrases have little textual or semantic connection.

## Important

This is a rule-generated weak annotation (`coarse_rule_v1`). The labels are
accepted for auxiliary training without manual review. The
`needs_review` column is retained only as provenance and does not block use.
""",
        encoding="utf-8",
    )

    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
