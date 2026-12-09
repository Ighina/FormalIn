# FormalIn2: purpose and the two studies ahead

Updated 2026-12-09 at the user's direction.

## Purpose

**A lightweight faithfulness checker for natural-language–Lean pairs, extensible to any kind of error.**

- *Lightweight*: one forward pass of a 7–8B model and a linear probe on a few attention heads; no proof search, no
  second large model at inference time.
- *Extensible*: any kind of unfaithfulness that can be reproduced by perturbing a correct Lean statement becomes a
  new category. Adding one means writing a generator and letting Lean certify the edits; the probe is then retrained.
  T5 and T6 were added this way in one day from a Lean expert's two examples.
- *Run on collections*: it scores every pair in a collection and flags those likely unfaithful, per category, so
  people (or an agent) look at a short list instead of everything.

The research question stays the same (can internal states identify unfaithful autoformalization?); the checker is
what a positive answer buys, and the two studies below test whether it is useful outside synthetic data.

## Study 1: pilot flagging study, checked by Claude and humans

**Question.** On real collections, how often is a flag right, and how many known errors does the checker find?

**Collections.**
- Benchmarks with known defects: miniF2F, ProofNet, FormalMath, CombiBench, ProverBench, using the defects reported
  and mechanically certified by the "Faults in Our Formal Benchmarking" audit (398 certified issues; checkers and
  corrected snapshots public). This gives recall against known errors.
- Formal Conjectures (Google DeepMind): 2,615 statements, 836 solved problems with informal sources; versioned
  releases, so later fixes give a second source of ground truth.
- PutnamBench.

**Procedure.**
1. Score every pair with the checker: one score per category (T1–T6) and a joint score. Statements are read in the
   order informal first, Lean second, at the last Lean token (best position in the pilot).
2. Sample for review: the top 100 flags per collection, 50 per category where enough exist, and 100 random pairs
   for the base rate. Reviewers do not see the score or the flag.
3. Review by Claude: an agent with Lean access reads the informal statement and the Lean statement, may compile,
   evaluate or try small counterexamples, and returns faithful / unfaithful, the category, and a one-line reason.
   Two independent runs per pair.
4. Review by humans: a Lean-literate expert on a subset (about 150 pairs stratified by flag and category), to
   measure how far Claude's verdicts can be trusted.

**Measures.** Precision of flags at fixed budgets (top 1%, 5%, 10%); recall of the audit's certified defects;
agreement between Claude and the human (Cohen's κ) and between the two Claude runs; comparison with size-matched
judges and with the audit's static checkers on the same pairs; per-category precision.

**Risks.** Real errors may not look like synthetic edits (T5 already showed that a category can be invisible to a
probe that did not train on it); the categories may not cover what occurs (the review records "other" errors, which
become candidate categories); Claude's verdicts need the human subset to be trusted.

## Study 2: longitudinal study of prevalence

**Question.** How common is each kind of unfaithfulness in collections of mathematics with Lean code, and how does
it change over time and by source?

**Collections**, by date and source:
- Benchmarks by year: miniF2F (2021), ProofNet (2023), Lean-Workbook (2024, model-written), FormalMATH (2025),
  Formal Conjectures releases (2025–2026), and their later corrected versions.
- Research-level mathematics: the blueprint-project benchmark (619 pairs from six formalization projects), the
  AnnalsChallenge set (main results of Annals of Mathematics papers, 50 statements), Paper2Lean's OPTPAPER-20, and
  a collection to be built of arXiv papers that link a Lean repository.
- Human-written versus model-written formalizations, where the source says which.

**Estimating prevalence.** A flag rate is not a prevalence. Use Study 1's precision and recall per category and
domain to correct the flag counts (adjusted classify-and-count), with bootstrap intervals; report per collection,
per release and per category, and the change between releases of the same collection.

**Risks.** Domain shift from competition mathematics to research mathematics (the checker was trained on miniF2F
and Lean-Workbook); corrections from Study 1 only transfer to similar domains; some collections lack informal
statements, or have informal statements written after the Lean.

## Order

Study 1 first: its precision and recall are needed to turn Study 2's flags into prevalence. Both wait on the
padding-artefact control (2026-12-09) and the scale results.

## Sources

- Faults in Our Formal Benchmarking: https://arxiv.org/pdf/2606.29493 (checkers: github.com/Shashi456/atp-checkers)
- Formal Conjectures: https://arxiv.org/abs/2605.13171 and https://github.com/google-deepmind/formal-conjectures
- Blueprint-project benchmark: https://arxiv.org/pdf/2406.07222
- AnnalsChallenge: https://arxiv.org/pdf/2610.18301
- Paper2Lean: https://arxiv.org/pdf/2611.26272
- Lean Workbook: https://arxiv.org/abs/2406.03847v2
