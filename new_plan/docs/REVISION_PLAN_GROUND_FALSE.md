# FormalIn2: revision plan after Ground False

Draft, 2026-12-10. Supersedes the study order in `PURPOSE_AND_STUDIES.md` where they differ.

---

## 1. What changed

**Ground False** (An, Min, Si, Bastani; ICML 2026 AI for Math workshop; NeurIPS 2026 Evaluations and Datasets
track) audits formal mathematics benchmarks with Lean provability checks, an LLM faithfulness judge and human review
to consensus. It finds 56% of ProofNet's formal statements unfaithful (28–29% outright false) and unfaithful-ground-
truth rates from 3% (PutnamBench) to 74% (ProverBench) in seven other benchmarks. It releases ProofNet-Verified
(367 corrected statements, per-problem error labels, Apache-2.0) and a taxonomy of real errors, of which the most
frequent on ProofNet# are: misunderstanding the informal statement (30), misunderstanding Mathlib (24), missing
implicit premise (17), misunderstanding Lean (14), missing premise (6), extra conclusion (3). Of 103 errors, 63 make
the statement false and 40 keep it true.

Two neighbouring papers matter as well: **Faults in Our Formal Benchmarking** (static checkers over five benchmarks,
398 machine-certified defects) and **Beyond LLM Judge** (Mei and Douglas; frontier-model judging, back-translation,
numerical and vacuity checks for formalizing the DLMF).

**What they settle.** Benchmark ground truths are often wrong; careful audits can find and classify the errors; a
frontier-model pipeline with mechanical checks accepts few incorrect statements.

**What they leave open, and FormalIn2 addresses.**
1. *Cost and scale.* Their pipelines need human consensus or several frontier-model calls per statement. A checker
   that runs in one forward pass of a 7–8B model can audit collections no one will audit by hand, and repeat the
   audit as collections change.
2. *Use in the loop.* A cheap per-category warning while a mathematician (or an agent) formalizes a paper, before
   anything is proved.
3. *Per-category prevalence at scale and over time*, which a manual audit cannot give.

**What we gain from them.** Human-verified labels on real errors (ProofNet-Verified, and whatever Ground False
releases for the other benchmarks), certified defects (Faults), labelled research-level sets (Beyond LLM Judge), and
a taxonomy grounded in real errors with their frequencies. Our checker can be validated against these labels with
no human supervision of our own at inference time.

**What it costs us.** (a) Our "faithful" training pairs come from benchmarks now known to contain errors (miniF2F
was audited by Faults; Lean-Workbook is model-written and unaudited), so the faithful class is noisy and some
perturbations were applied to statements that were already wrong. (b) Our taxonomy was chosen without reference to
real error frequencies. (c) Study 2 as planned would re-measure benchmarks Ground False has already audited by hand.
(d) For FormalIn: the ProofNetVerif experiments rest on ProofNet reference formalizations, which are mostly
unfaithful by Ground False's count; that result needs re-scoring against ProofNet-Verified or a stated limitation
(handed to the FormalIn paper thread).

**Revised claim.** A lightweight checker, trained only on certified synthetic edits of clean pairs, flags real
unfaithful formalizations, by category, about as well as audits that use humans or frontier models, at a small
fraction of the cost; this makes in-the-loop warnings and longitudinal prevalence studies possible.

---

## 2. Starting dataset (user's point 2)

The base pairs must be as faithful as we can make them, and the evaluation sets must be disjoint from them.

### 2.1 Roles

| role | collection | why |
|---|---|---|
| **evaluation, real errors** | ProofNet (original) against ProofNet-Verified | human-verified faithful/unfaithful labels with error categories; research-flavoured textbook statements |
| | benchmarks audited by Ground False and Faults (miniF2F, FormalMath, CombiBench, ProverBench, PutnamBench), with their labels | real errors at known rates; tests prevalence estimates |
| | Beyond LLM Judge sets (DLMF mutations and misprints; Beyond Compilation; ProofNet verdicts) | research-level; frontier baseline numbers to compare with |
| **training base** | Lean-Workbook, cleaned (2.2), problems disjoint from every evaluation set | large, outside the audited benchmarks |
| | optional: Compfiles, Mathlib statements with human docstrings | broaden style beyond contest problems |
| **use-case evaluation** | blueprint projects (619 pairs), Formal Conjectures solved problems, AnnalsChallenge, Paper2Lean | research mathematics written by mathematicians |

miniF2F moves from training to evaluation: it has audited labels, and training on it would leak into the test.

### 2.2 Cleaning the training base (automatic, no humans)

A pair enters the base only if it passes all of:
1. compiles with `autoImplicit false` under current Lean/Mathlib;
2. the original is proved (our pipeline: deterministic tactics, DeepSeek-Prover, Claude), so it is at least true;
3. no vacuity: hypotheses not contradictory, conclusion not provable without them (our December checks);
4. the static checkers released with Faults in Our Formal Benchmarking raise nothing;
5. agreement of two independent signals that the Lean matches the text: a back-translation check (Lean → English →
   compared with the informal statement, as in Beyond LLM Judge) and a judge of a different model family.

Pairs failing any check are not discarded silently: they are kept as a separate "suspect" pool and later scored by
the checker (an internal consistency test).

**Residual noise is measured, not assumed away**: a random sample of 200 cleaned pairs is audited with the Ground
False protocol (LLM judge plus Lean), and the estimated unfaithful rate is reported. Target: under 5%.

### 2.3 Disjointness

Remove from the training base every problem that is a near duplicate (character n-gram cosine ≥ 0.8 on the informal
statement, or on the Lean statement) of any evaluation problem; the pilot found 5% of sampled miniF2F problems
almost verbatim in Lean-Workbook, so this matters.

---

## 3. How synthetic errors are created (user's point 1)

### 3.1 Ground the taxonomy in real errors

Map our categories to Ground False's and fill the gaps, so that the training distribution covers what actually
occurs:

| Ground False category (ProofNet# count) | our category | status |
|---|---|---|
| misunderstanding the informal statement (30) | T1–T3 (numbers, relations, logic) | implemented; too generic, see 3.2 |
| misunderstanding Mathlib (24) | **T7, revived as Mathlib-semantics edits** | to build: definition swaps with similar names (`Finset.range n` vs `Finset.Icc 1 n`, `Int.floor`/`Int.ceil`, `Nat.factorial`/`Nat.choose` arguments), conventions (`x / 0 = 0`, truncated `ℕ` subtraction, `Real.sqrt` and `Real.log` of negatives), set-builder and `Set.Icc`/`Set.Ioo` ends |
| missing implicit premise (17) | T4 deletion, T6 premise drop | implemented; add domain-condition drops (`x ≠ 0`, `0 < n`, `Fintype`, `Nonempty`) |
| misunderstanding Lean (14) | T5 (types, coercions) | implemented; add coercion placement (`((a / b : ℕ) : ℝ)` vs `(a : ℝ) / b`) |
| missing premise (6) | T4 / T6 | implemented |
| extra conclusion (3) | new: add a conjunct to the conclusion | to build (inverse of T6) |

Training mixes categories in proportion to real frequencies (re-weighted), and per-category results are always
reported, so that a category that is rare in reality cannot dominate.

### 3.2 Make edits look like real errors

1. **Learn from real error pairs.** ProofNet original → ProofNet-Verified gives about 100 real (wrong, corrected)
   pairs. Characterise them: edit size in tokens, where the edit is (hypothesis, conclusion, binder types),
   relation to the correct statement (weaker, stronger, incomparable, as Ground False labels them). Report the same
   statistics for our synthetic edits and change the generators until the distributions are close. These pairs are
   used for *describing* errors only, never for training, so the evaluation stays clean; the description uses the
   validation half only, the test half is untouched.
2. **Error transplant (new generator).** Claude is given a real error pattern from the validation half and a new,
   correct statement, and proposes the same kind of mistake there; Lean then certifies it as for every other edit.
   The label still comes from Lean, never from the model.
3. **Hard edits.** For each category, keep edits whose surprisal under the encoder is close to the original's
   (the edit is not "obviously odd"). Report results on all edits and on this hard subset; the hard subset is the
   honest test of whether the checker reads faithfulness rather than oddness.
4. **Relation labels.** For every certified edit, record the logical relation to the original with the Lean checks
   we already run (each direction derivable or not): weaker, stronger, incomparable, equivalent. This matches Ground
   False's labels and lets results be broken down the same way.

### 3.4 First measurements (2026-12-11) and what they change

Checkers trained on the current synthetic edits score 0.65 AUROC on ProofNet-Verified's real errors (probe; judge
0.62, surprisal 0.51), against about 0.98 on held-out synthetic edits. The validation half of ProofNet-Verified
(problems split by hash; the test half is untouched, `evalsets/ground_false_split.json`) shows why:

| | real errors (130, validation half) | our unfaithful edits (11,968) |
|---|---|---|
| tokens changed, median (IQR) | 14 (5–22) | 1 (1–3) |
| share of the statement changed | 22% | 4% |
| separate changed places | 3 | 1 |
| where | both hypotheses and conclusion 48%, hypotheses only 30%, conclusion only 22% | conclusion 84% |
| mathematics | textbook algebra, topology, analysis, linear algebra | contest arithmetic and inequalities |

The real errors are not number or symbol swaps. Typical ones: the wrong algebraic structure (`Group` for
`CommGroup`, an `instance … : CommRing R` in place of a commutativity statement); a missing typeclass premise
(`[Nonempty I]`, `[T2Space α]`); quantifier or implication scope (`∃ v, (A → B)` for `(∃ v, A) → B`); global for
restricted quantification (`∀ x` for `∀ x ∈ Ω`, `Continuous` for `ContinuousOn`); Mathlib near-synonyms (`⊂` for
`⊆`, `IsOpen` statements for `IsInducing`, `∃!` with an extra property); a specialised field (`ℂ` for `RCLike F`);
missing side conditions (`0 < n`). Correct and wrong versions also differ by harmless rewording, so the faithful side
must contain such rewordings too.

**Consequences.**
1. *Base data must include abstract mathematics*, not only contest problems. Candidates: Mathlib theorems with
   their docstrings (true by construction, proofs available), Herald's Mathlib NL–Lean pairs, textbook sets other
   than ProofNet (disjointness filter applies).
2. *New generator families, shaped on the list above*: structure and typeclass changes (weaken/strengthen
   `Group`/`CommGroup`, `Ring`/`Field`, drop `Nonempty`, `T2Space`, `FiniteDimensional`, specialise `RCLike` to `ℂ`
   or `ℝ`); quantifier and implication scope moves; restricted ↔ global quantification (`∀ x ∈ s`, `…On`
   predicates); Mathlib near-synonyms (`⊂`/`⊆`, `Icc`/`Ioo`, `Finset.range`/`Icc`, `∃`/`∃!`, `closure`/`interior`,
   `Prime` on `ℤ` vs `Nat.Prime`); side-condition drops; extra conjunct. Several edits per statement, combined with
   certified-equivalent rewording, to match the real size and spread.
3. *Model-made errors*: sample formalizations of the same informal statement from weaker autoformalizers (and
   Claude asked for a named mistake type), and keep those that are provably not equivalent to the reference. These
   are errors as they actually arise.
4. *Labels for abstract statements*: truth-value certificates are hard outside arithmetic. Label an edit unfaithful
   when the prover cannot derive it from the original or the original from it, after equivalence attempts in both
   directions; measure the residual noise on an audited sample (Ground False protocol), as for the training base.
5. *Target statistics*: the generated unfaithful set should match the real median edit size, number of places and
   hypothesis/conclusion split before any model is retrained; checked on the validation half only.

### 3.3 Keep the controls that worked

- Equivalent rewrites (certified) as faithful-but-edited controls, in every category.
- One edit per problem in category-specific evaluations; problem-level splits.
- **Activations without padding** (one row at a time, or right padding): the padding artefact is removed at source
  rather than controlled afterwards.
- Lean-only, surprisal and surface-form controls on every headline number.

---

## 4. Validation against human-audited labels (no human supervision of ours)

On each evaluation collection:
1. **Detection.** AUROC and precision of flags at fixed budgets (top 5%, 10%, 20%), overall and per Ground False
   category; recall of certified defects (Faults).
2. **Prevalence.** The checker's estimated unfaithful rate (flag counts corrected with precision and recall measured
   on a calibration half) against the audited rate, per benchmark: ProofNet 56%, PutnamBench 3%, ProverBench 74%,
   and the others. This is the key test for the longitudinal claim.
3. **Baselines on the same pairs.** Surprisal features; a LoRA classifier trained on the same synthetic data;
   size-matched judges; a frontier judge (one GPT- or Claude-class model, direct prompt); the Beyond LLM Judge
   numbers where they report on the same sets; and cost per pair for each.
4. **What counts as success.** The checker's prevalence estimates fall within the audits' uncertainty for most
   benchmarks; its precision at a 10% budget is close to a frontier judge's at a small fraction of the cost.
   Pre-registered before scoring the test halves.

---

## 5. The use case: warnings while formalizing research mathematics

**Setting.** A mathematician (or an agent such as Claude Code) formalizes statements from a paper. The checker reads
each (informal, Lean) pair as it is written and warns, by category, before any proof effort.

**Study.**
1. *Replay*: blueprint projects keep the history of their statements; score earlier versions that were later
   corrected, and check whether the checker would have warned before the fix (no human time needed).
2. *Agent loop*: Claude Code formalizes research-level statements (AnnalsChallenge, Formal Conjectures solved
   problems); the checker's warnings are compared with an audit of the final statements (Ground False protocol);
   measured as errors caught per warning read.
3. *With a mathematician* (later, with the Lean expert): a short session formalizing statements from a real paper,
   with and without warnings.

Latency and cost per pair are reported (one forward pass on a single GPU, or CPU).

---

## 6. Longitudinal study, repositioned

Only collections a manual audit has not covered, or covers once: Formal Conjectures across its tagged releases;
research-level sets (blueprints, AnnalsChallenge, Paper2Lean, arXiv papers linking Lean repositories); large
model-written corpora (Lean-Workbook and successors, synthetic autoformalization datasets) by release date; human-
versus model-written where the source says which. The benchmarks Ground False audited serve as calibration points,
not as findings. Prevalence is reported per category with intervals from Section 4's calibration.

---

## 7. What happens to the current results

- **Kept as development results** (reported as the pilot and the scale run on Lean-Workbook and miniF2F): the
  method, the controls, the read-position and specialist-vs-general findings, the judge comparisons.
- **Rebuilt**: the training base (Section 2), the generators (Section 3), the activations (no padding); then the
  probes, refitted with the shared-configuration protocol.
- **Pending and still decisive**: the surprisal and LoRA comparisons (submitted; GPU queue stalled). If LoRA matches
  the probe, the tool can be a LoRA classifier, and the probe's case rests on extensibility, data efficiency and
  cost, which those runs measure.

---

## 8. Order of work

1. Surprisal and LoRA comparisons (running when the queue moves).
2. Download and align the evaluation sets: ProofNet-Verified with labels, Faults' certified defects, Beyond LLM Judge
   sets; disjointness filter (Section 2.3).
3. Clean the training base (Section 2.2) and measure its residual noise.
4. Characterise real errors (Section 3.2.1) and extend the generators (T7 Mathlib semantics, implicit premises,
   coercion placement, extra conclusion, error transplant).
5. Regenerate, certify, extract without padding, refit.
6. Validation (Section 4), pre-registered.
7. Use case replay (5.1), then the agent loop (5.2).
8. Longitudinal study (Section 6).

## 9. Risks

- Real errors may still differ from certified synthetic edits; the hard subset and the real-error statistics show
  how much.
- Ground False's labels for benchmarks other than ProofNet may not be released per problem; then only rates are
  available for those, which still serves the prevalence test.
- Cleaning shrinks the training base; Lean-Workbook is large enough (57,321 problems) that a strict filter still
  leaves thousands of pairs.
- The checker was developed on contest mathematics; research-level statements are the real test (Sections 5 and 6).

## Sources

- Ground False: https://icml.cc/virtual/2026/82611 and https://neurips.cc/virtual/2026/poster/139101; data:
  https://github.com/marcusm117/ProofNet-Verified
- Faults in Our Formal Benchmarking: https://arxiv.org/pdf/2606.29493
- Beyond LLM Judge (Mei and Douglas): https://arxiv.org/html/2610.20573v1
- Beyond Compilation: https://arxiv.org/pdf/2606.31002
