# NEGATIVE_OTHER coarse subtype annotation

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
