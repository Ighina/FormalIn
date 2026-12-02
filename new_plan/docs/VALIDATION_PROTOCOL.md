# Validation protocol

Code: `flp/validation.py` (certificates), `flp/build.py` (stages), `flp/lean.py` (running Lean).

## Stages

1. **Parse** and 2. **elaborate**: the candidate is compiled as `theorem … := by sorry` with `autoImplicit false`
   under `import Mathlib, Aesop; open BigOperators Real Nat Topology Rat`. Lean's message decides between
   `parse_failed` and `elaboration_failed`. Both are kept in the files and excluded from every dataset.
3. **Semantic validation** by Lean proofs only.
4. **Status**: `confirmed_non_equivalent`, `confirmed_equivalent`, `unresolved`, `parse_failed`,
   `elaboration_failed`. A timeout or a failed search is `unresolved`.

## What counts as a certificate

A declaration is accepted only on positive evidence: Lean lists its axioms, the list is within
`{propext, Classical.choice, Quot.sound}` (plus the two statement axioms for `interderivable`), it contains no
`sorryAx`, and no error message falls inside the declaration. All certificates are stored as Lean text in
`certificates.jsonl` and compiled once more in `finalize`.

| kind | content | proves |
|---|---|---|
| `truth_value` | a proof of P, a proof of `¬ P'`, and `theorem cert : ¬ (P ↔ P') := fun h => neg (h.mp @orig)` | non-equivalence |
| `both_true` | proofs of P and of P', and `cert : P ↔ P'` | equivalence of the closed statements |
| `interderivable` | P and P' as axioms; P' from P and P from P' with a fixed list of weak tactics | equivalence, and the same content |
| `component` | for a hypothesis edit h → h': `¬ ∀ x, (h ↔ h')` at a concrete point | the hypothesis itself changed |

P and P' are the closed statements `∀ binders, conclusion`.

## The point that needs a decision

`¬ (P ↔ P')` for closed statements is true exactly when one is true and the other false. The source statements are
true, so:

- a perturbation is `confirmed_non_equivalent` **iff it makes the statement false** (and both facts were proved);
- a perturbation that leaves the statement true is formally *equivalent* to the original, however different it
  reads: deleting an unneeded hypothesis, adding one, strengthening one, replacing `<` by `≤` in the conclusion.

So the plan's primary negative set is, by construction, the **validity-flipping** perturbations. The others are
not thrown away and not called negatives:

| group | definition | label |
|---|---|---|
| `original` | source statement, compiles | 1 |
| `primary_unfaithful` | T1-T4, `truth_value` certificate | 0 |
| `equivalent_control` | EQ rewrite with an `interderivable` certificate, or (when the statement is trivially provable) a `both_true` one | 1 (used in B2 and as Control A) |
| `perturbation_equivalent` | T1-T4 edit that is `interderivable` with the original, neither statement being provable by the weak tactics alone (the edit did nothing) | none |
| `validity_preserving` | T1-T4, both statements proved true, not interderivable | none |
| `validity_preserving_component_differs` | as above, and a `component` certificate shows the hypothesis changed | none |
| `unresolved` | no certificate | none |
| `control_broken` | an EQ rewrite that turned out to flip the truth value (generator bug) | none |

`validity_preserving*` is the population "unfaithful, but still a theorem". It is scored by the trained probes and
reported next to the controls, never used for training in the pilot.

## Proof search (not part of the trusted base)

Search only proposes proofs; Lean decides.

- **Deterministic** (`certify-cheap`): proofs shipped with Lean-Workbook; 16 tactics for P and P'
  (`norm_num`, `simp`, `decide`, `omega`, `linarith`, `nlinarith`, `positivity`, `aesop`, …), each its own
  declaration with 100k heartbeats; 8 tactics for `¬ P'`; refutation by instantiation on a fixed grid of witnesses
  when every explicit variable is numeric (`intro h; have h1 := h w… (by norm_num)…; norm_num at h1`); the weak
  ladder for interderivability; the witness grid for hypothesis components.
- **Neural** (`prover-export` / `prover-import`): DeepSeek-Prover-V2-7B samples 2 proofs for each still-open P,
  P' and `¬ P'`. Proof bodies are re-attached to our own statement text and compiled by `flp`. This is proof
  search, not a judgement: nothing the model says is used unless Lean accepts it.

## Known limits

- Incomplete by nature: `unresolved` is large for hard statements (olympiad inequalities whose perturbed version
  is false only at awkward points).
- `truth_value` needs a proof of the *original*; problems the search cannot prove contribute no negatives.
- `interderivable` uses weak tactics on purpose; some true equivalences are missed and stay `unresolved`.
- `component` covers hypotheses over at most three numeric variables. Conclusion edits that keep the statement
  true have no componentwise certificate yet (it would need a witness that satisfies the hypotheses).
