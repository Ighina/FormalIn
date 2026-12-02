# Milestone 0 - repository audit (2026-12-02)

What exists in `LeanSteer/` and what the new plan reuses. Facts recorded in `configs/model.yaml`,
`configs/datasets.yaml`, `configs/environment.yaml`.

## Reused as is

| need | existing component | notes |
|---|---|---|
| model checkpoints | `leansteer/models/registry.py` | Goedel-Formalizer-V2-8B (primary), Kimina-Autoformalizer-7B, Herald_translator, StepFun-Formalizer-7B; shared offline HF cache |
| model loading | `leansteer.run.collect.get_backend` → `leansteer.models.backend.HFBackend` | bfloat16, one GPU |
| activation extraction | `HFBackend.capture(prompts, anchor_weights)` | residual stream after every block (layer 0 = embeddings), any weighted read position; used unchanged |
| Lean toolchain | `/scratch/datasets/lean-stockfish/mathlib` | Lean 4.33.1 + Mathlib, shared and read-only; the `lean` binary is called directly (running `lake` there once tried to re-clone Mathlib) |
| proof search | `leansteer.cli prove-custom-gen` (DeepSeek-Prover-V2-7B through vLLM) | used only to *find* proofs; `flp` re-checks each one |
| text baseline | `leansteer.analysis.modernbert.train_eval` | fine-tuned ModernBERT, same rows and split as the probe |
| job running | `gpuq submit`, `systemd-run --user` | detached processes are killed by the harness |

## Not reused, and why

| existing component | why not |
|---|---|
| prompt templates (`build_prompt`) | they ask the model to *formalize*; the plan needs a retrospective pair (informal + candidate Lean). The pair is wrapped in each model's own chat template instead (`flp/activations.py`). This is a new template, documented there. |
| dataset loaders | the repository has FaithformBench-AF, PRM800K, ProcessBench, ProofNetVerif; no miniF2F or Lean-Workbook loader with informal statements. Both were downloaded on 2026-12-02 (`configs/datasets.yaml`). |
| probe training (`leansteer.analysis.sweep`, `probes`) | built around FaithformBench step variants and their task tables. The plan's primary probe is a plain logistic regression per layer, re-implemented in 60 lines (`flp/probes.py`). |
| `leansteer.analysis.equiv` | the idea (derive each statement from the other with weak tactics, positive evidence from `#print axioms`) is carried over; the code is re-written in `flp/validation.py` so that `new_plan/` does not depend on analysis code of the other study. |
| prover verification (`prove-custom-verify`) | it stores a verdict but not *which* proof passed; certificates need the proof text, so `flp` verifies the candidates itself. |

## Incompatibilities found

1. **Lean version.** miniF2F and Lean-Workbook target Mathlib of 2024 (Lean 4.8-4.9); the only usable build here is
   4.33.1. 61 of 500 sampled statements used `∑ x in s, f`, which no longer parses. They are ported token by token
   to `∑ x ∈ s, f` (`flp.datasets.port`); the source text is kept in `lean_statement_source` and the rewrite is
   listed in `normalisations`. Statements that still fail to compile are excluded and counted.
2. **`autoImplicit`.** A plain `lean` run auto-binds unknown identifiers, which hides typos. Every statement here is
   compiled with `autoImplicit false`; Lean-Workbook statements that relied on auto-bound variables are excluded.
3. **Lean-Workbook is not human-verified.** Its formal statements were written by a model and filtered; "trusted
   original" means "as published". 300 of the 400 sampled problems are drawn from those that ship a proof.
4. **Baseline reproduction.** The existing pipeline was exercised end to end on the same day by the other study
   (ProofNetVerif activations and probes, `leansteer.cli verif-collect / verif-eval`, test AUROC 0.86-0.88). Command:
   `PYTHONPATH=. python -m leansteer.cli verif-eval -c configs/context.yaml --models goedel kimina herald stepfun`.

## Decisions that the plan left open

- **One model or four.** The plan says "the existing auto-formaliser". Goedel is the primary; the other three run
  through the same code and are reported separately.
- **What "non-equivalent" means formally.** See `VALIDATION_PROTOCOL.md`: the literal `¬(P ↔ P')` on closed
  statements holds exactly when the perturbation flips the truth value. Perturbations that keep the statement true
  are a separate, explicitly labelled group, not negatives.
