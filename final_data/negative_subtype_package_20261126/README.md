# NEGATIVE_OTHER subtype auxiliary data

## Labels

- `冲突或相反` -> `negative_subtype_id=0`
- `相近但不等价` -> `negative_subtype_id=1`
- `无关` -> `negative_subtype_id=2`

The official four-class `label` is unchanged. The subtype is auxiliary training
information only.

## Contents

- `original_backup/`: byte-for-byte copies of the original Train/Dev participant
  and reference files, plus their SHA256 values in `manifest.json`.
- `annotated/negative_subtype_aux/`: full annotated files, NEGATIVE-only files,
  and low-confidence provenance lists.
- `script/annotate_negative_subtypes.py`: deterministic annotation generator.

## Primary training file

`annotated/negative_subtype_aux/train/dico_nli_train_track1_reference_with_negative_subtype.csv`

Use the official `label` as the four-class target and
`negative_subtype_id` only on NEGATIVE_OTHER rows as auxiliary supervision.

Dev subtype labels are for diagnostic analysis and should not be used as
training labels.
