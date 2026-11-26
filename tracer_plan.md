# Tracer-label pilot: plan fixed before the test split is scored

Written 2026-11-26, after the label rule, the audit read and the validation-only run, and **before** any probe or
control was scored on the test problems. Code: `leansteer/analysis/tracer.py` (`tracer-label`, `tracer-probe`).

## Question

When a corruption plants a wrong number in a step, the autoformalizer either writes that number into its Lean
statement (kept) or does not (lost; usually it writes the original number back). Can the model's state, read before
it generates, tell which will happen?

## Label (frozen)

- Perturbed step whose corruption replaces exactly one number of the true step.
- Eligible if the planted number is not in the premises, the true step or the clean twin's statement, and the clean
  twin's statement contains the original number.
- `kept` = planted number occurs in the perturbed step's statement; `lost` otherwise (`restored` when the original
  number occurs instead). String match on normalised numbers, with `a / b` values and percent forms accepted.
- Outputs that fail (type-check or autoformalization failure) are excluded: they are not formalizations.
- Source for probing: the benchmark's stored outputs, all problems. Second source for a check: our fresh greedy
  formalizations of the held-out pairs.

## What was seen before fixing this plan

- Label counts and the cross-tabulation with the prover verdict, both sources, all four models.
- 40 of the 200 audit entries (`report/tracer_audit.md`), read by the assistant: 39 labels right, 1 wrong (the
  planted number occurred incidentally in an unrelated statement), 2 with a questionable planted/original pairing.
  The remaining 160 have not been read by anyone; the 95 % bar on 200 pairs is not yet met by a human audit.
- Validation AUROC of the probe (fit problems only, scored on validation): Goedel 0.720, StepFun 0.623,
  Kimina 0.724, Herald 0.679.
- Nothing from the test problems: no probe score, no control score.

## Method (frozen, from the iteration-2 sweep; no tuning on this label)

- Top 64 attention heads, activations averaged over the step's tokens; heads ranked on the training rows only.
- One-hidden-layer MLP, 64 units, weight decay 0.01, dropout 0.3; epochs as chosen on validation above
  (4 / 3 / 2 / 8); refitted on fit + validation; scored once on test. Three seeds; the first is the reported one.
- Split: the iteration-2 problem split (661 fit / 164 validation / 354 test problems).

## Controls

1. ModernBERT fine-tuned on the same text (premises + perturbed step), same rows.
2. TF-IDF + logistic regression on the same text.
3. The same probe read from each *other* autoformalizer's activations, trained on this model's labels.
4. Qwen2.5-7B and Llama-3.1-8B judge scores (truth of the step) as predictors.
5. The iteration-2 falsity and sycophancy probe scores as predictors.
6. Shuffled-label null, 200 permutations, head ranking redone inside each.

## Pass marks (primary outcome: lost vs kept, benchmark outputs, test problems)

- **Readable:** test AUROC ≥ 0.65 **and** the lead over ModernBERT and over TF-IDF is ≥ 0.05 with a 95 % interval
  (bootstrap over problems) that excludes 0, **and** the AUROC exceeds the 95th percentile of the shuffled-label
  null. Required in at least three of the four autoformalizers.
- **Belongs to the model:** in the models that pass, the lead over the best other-model probe is ≥ 0.05 with an
  interval that excludes 0. If not, the reading is "an obviously wrong number is easy to see for any model".
- **Stop:** AUROC < 0.60 in three or more autoformalizers.
- Anything in between is reported as "weakly readable" without further claims.

Secondary, reported without pass marks: AUROC on the fresh held-out formalizations; controls 4 and 5.

## Not part of this pilot

Steering or any intervention on the tracer outcome; non-numeric corruptions; other read positions or classifiers.
