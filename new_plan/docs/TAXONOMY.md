# Taxonomy

Registry: `flp/taxonomy.py`. Generators: `flp/perturb/`. Each generator returns every edit of its subtype it can
make on a statement (one per eligible node); the builder picks with an RNG seeded by
`(seed, example_id, taxonomy, subtype)`.

| ID | category | status | region edited | subtypes (level) |
|---|---|---|---|---|
| T1 | Numerical and symbolic errors | implemented | conclusion | constant_replacement (P1), coefficient_replacement (P1), exponent_replacement (P1), index_modification (P1), sign_modification (P1), variable_substitution (P1) |
| T2 | Relational and operational errors | implemented | conclusion | equality_inequality, strictness, direction_reversal, add_sub, mul_div, max_min (all P2) |
| T3 | Logical structure errors | implemented | conclusion (converse also moves the last hypothesis) | quantifier_swap (P3), implication_reversal (P3), converse (P3), and_or (P2), negation_insertion (P3), negation_removal (P3), scope_change (P3) |
| T4 | Hypothesis and assumption errors | implemented | hypotheses only | hypothesis_deletion (P3), hypothesis_insertion (P3), hypothesis_strengthening (P2), hypothesis_weakening (P2), condition_modification (P1) |
| T5 | Domain and type errors | `not_implemented` | – | – |
| T6 | Structural and completeness errors | `not_implemented` | – | – |
| T7 | Definition and semantic interpretation errors | `not_implemented` | – | – |
| EQ | Equivalent transformations (controls) | implemented | conclusion or hypotheses | relation_flip, eq_symm, and_comm, or_comm, hypothesis_reorder, hypothesis_rename |

T5-T7 produce a `not_implemented` line per source problem in `generation_log.jsonl`; nothing is substituted for them.

Levels describe scope (P1 one component, P2 a relationship, P3 structure), not severity. `n_nodes` (tokens removed
plus inserted) and `n_ops` are stored for every candidate.

## How statements are edited

`flp/lean_syntax.py` tokenises a statement losslessly (each token keeps the whitespace before it, so an untouched
statement renders byte for byte) and recovers structure from bracket depth and operator precedence: binders,
hypotheses vs variables, the conclusion, and inside propositions the atoms separated by `→ ↔ ∧ ∨` under `∀ ∃ ¬`.
Edits replace, remove or exchange whole tokens or whole spans found this way. There is no regular-expression
substitution on source text.

**Limitation.** This is not Lean's parser. Notation the token tree does not understand (set-builder bodies,
`fun` binders at depth 0, user notation) is left alone or yields an edit that Lean then rejects; such candidates
are kept with `elaboration_status: failed`. A Lean metaprogram operating on `Syntax`/`Expr` would be the faithful
implementation and is the natural next step if the pilot is continued.

## Design rules

- T1-T3 never touch a hypothesis; T4 never touches the conclusion. A changed number inside a hypothesis is T4
  `condition_modification`, not T1.
- Every candidate keeps the original informal statement.
- A generator with no eligible node is logged (`no_eligible_node`), not skipped silently.
