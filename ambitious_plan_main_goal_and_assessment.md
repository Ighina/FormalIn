# FormOSA: Formalising in multiple languages Over shared internal States from Autoformalisers

Ambitious follow-up to FormalIn2. Written 2026-12-04; project named FormOSA by the user the same day. Builds on the
Lean-perturbation pilot (FormalIn2, `new_plan/`). Status: proposal, nothing run.

**Basic question:** can we identify internal logical directions in LLMs by fitting formal-language-invariant
probes that predict corrupted (unfaithful) formalizations?

---

## 1. Main goal and research question

**Research question.** Does a language model hold a representation of *whether a formal statement says what the
informal statement says* that does not depend on which formal language the statement is written in? Concretely:
can a probe trained on Lean pairs, with a constraint that forces it to ignore the formal language, flag unfaithful
Isabelle (and a third, never-seen language) formalizations as well as a probe trained on that language?

**Hypothesis (H1).** Such a direction exists, lies in the middle-to-late layers, and is a property of the logical
content of the pair (hypotheses, conclusion, quantifier structure), not of the syntax of the formal language.

**What would count as "purely logical"**, as tests that can fail:

1. **Held-out language.** Trained on Lean and Isabelle under the invariance constraint, it detects unfaithfulness
   in a third language (Rocq or HOL Light) it never saw, close to a probe trained on that language.
2. **Language-blind.** The formal language cannot be read from the probe's projection (language-ID AUROC near 0.5),
   while it can be read from the full activation.
3. **Same answer on parallel statements.** For the same problem and the same kind of edit, the Lean and Isabelle
   versions get matching scores.
4. **Not truth.** It separates still-true, meaning-changed edits from faithful ones (the FormalIn2 class), and
   does it with the informal statement present far better than without it. Otherwise it is a "this formal statement
   is false" direction, which is interesting but different.
5. **Causal.** Moving the activation along the direction (or patching the subspace from an Isabelle run into the
   parallel Lean run) changes the model's own judgement of faithfulness, and the effect transfers across languages.

**Why it matters.** A positive answer would give a cheap faithfulness check that works for any proof assistant,
including ones with little training data, and evidence that models represent logical content separately from
formal syntax. A negative answer (the signal is language-specific) is also informative and publishable if the
tests above are run carefully.

---

## 2. What the pilot already gives us

- A perturbation and certification pipeline for Lean (`new_plan/flp`): 24 edit types in four categories, Lean
  certificates of truth flips and of equivalence, still-true edits as a second unfaithful class.
- The probing protocol: problem-level split, one configuration shared across encoders chosen on validation,
  attention-head and residual probes, size-matched judges, Lean-only control, surface-form control, seeds.
- Pilot numbers (Goedel, selected probe): truth-flipping 0.975, still-true 0.964, still-true vs equivalent rewrites
  0.938 test AUROC; Lean-alone probe 0.84–0.89; Qwen-7B judge 0.81–0.93.
- The main caveat that carries over: a large part of the signal is readable from the formal statement alone.
  Criterion 4 above exists because of it.

---

## 3. Extra resources needed

### 3.1 Formal languages, in order of priority

| language | why | parallel data with Lean | checker and certification tools | difficulty |
|---|---|---|---|---|
| **Isabelle/HOL** | different logic (HOL vs dependent types), different syntax, mature tools | miniF2F (488 problems, Isabelle version in the original miniF2F release); Wu et al. 2022 subset with human formalizations (260); ITPEval; KELPS (synthetic) | Isabelle 2025 + HOL heap; Python `isabelle-client` (server protocol); **Sledgehammer** to prove originals and equivalences; **Nitpick / Quickcheck** for counterexamples (replaces our witness grid, and is much stronger) | medium |
| **Rocq (Coq)** | held-out third language for test 1; dependent types like Lean but different syntax and libraries | miniF2F-rocq (478 of 488 translated, open, LLM4Rocq); ITPEval; KELPS | Rocq + MathComp; Pétanque or coq-lsp for machine interaction; weaker automation (`lia`, `nia`, `firstorder`, CoqHammer) | medium |
| HOL Light | second held-out language, same logic family as Isabelle | miniF2F (HOL Light version); ITPEval | OCaml toplevel; little Python tooling | high; optional |
| Metamath | very different surface (set.mm) | miniF2F (Metamath version) | `metamath-knife`; no automation for certificates | high; optional |
| SMT-LIB / TPTP (first-order) | equivalence and non-equivalence are decidable or easy for solvers, so certification is nearly free | none for competition maths; can be generated from simple fragments | Z3, cvc5, Vampire | low; good for a controlled sanity experiment |
| Dafny / Verus (code) | the code-verification use case the user cares about | Verina, CLEVER (specification vs natural-language intent) | Dafny verifier | medium; later phase |

### 3.2 Datasets

- **miniF2F, all languages**: the backbone, because the same 488 problems exist in Lean 4, Isabelle, Rocq,
  HOL Light and Metamath. Small: enough for evaluation, thin for training.
- **ITPEval** (Wu, George, Anandkumar; ICML/NeurIPS 2026): aligned theorems across Lean 4, Rocq, Isabelle and
  HOL Light; the reported size differs between the paper (6,848 theorems) and the Hugging Face card (about 1,700).
  Check before use.
- **KELPS** (2025): over 60,000 rule-generated parallel NL–Lean–Rocq–Isabelle pairs. Large but synthetic.
- **MMA** (Jiang et al., NeurIPS 2024): 332K informal–formal pairs from Isabelle's AFP and Lean's Mathlib,
  informalised by GPT-4. Not parallel across languages (different theorems), but the largest Isabelle source of
  NL–formal pairs; useful for training single-language probes.
- **Wu et al. 2022** Isabelle set: 260 miniF2F problems with human Isabelle formalizations.
- Existing Lean data from the pilot (miniF2F + Lean-Workbook).

Parallelism is needed only for criterion 3 and for matched comparisons. Labels never need a cross-language check:
each perturbation is certified inside its own language, so any NL–formal dataset in any language can be used.

### 3.3 Encoder models

The specialist autoformalizers used so far (Goedel, Kimina, Herald, StepFun) are trained for Lean. A shared
direction needs one encoder that reads every language competently. Candidates, to be compared in phase 0:

- **Llemma 7B / 34B**: pretrained on Proof-Pile-2, which contains Lean, Isabelle and Rocq code.
- **The MMA-fine-tuned models** (Jiang et al.): trained on Isabelle and Lean autoformalization; check weights.
- **General models**: Qwen3-14B and Qwen3-8B (cached), DeepSeek-Math-7B; DeepSeek-Prover-V2-7B (Lean-heavy).
- **Goedel-Formalizer-V2-8B** as the Lean-specialist reference: does specialism help or hurt transfer?

Whether a specialist is needed is an open question from FormalIn2; this plan answers it on the way.

### 3.4 Compute and tooling

- Isabelle 2025 install with a built HOL heap (about 1 GB plus about an hour to build); AFP optional (about 4 GB).
- Rocq + MathComp via opam; Pétanque for programmatic access.
- GPU: activations for about 20K–40K pairs per language per encoder; at the pilot's rate this is under an hour of
  one H200 per encoder and language. Proof search with an LLM prover for Isabelle and Rocq (no specialist open
  prover; use Claude Code through `claude -p` as in the pilot, plus Sledgehammer and CoqHammer).
- Budget for the agentic prover: the pilot spent about $90 for about 4,700 goals; expect $200–400 per additional
  language.
- People: one Isabelle-literate and one Rocq-literate reviewer for the taxonomy port and spot checks (this is also
  next step B of FormalIn2).

---

## 4. Implementation plan

### Phase 0: encoder choice and a quick go/no-go (1 week)

1. Install Isabelle and `isabelle-client`; compile the miniF2F Isabelle statements (expect version drift, as with
   Lean).
2. On miniF2F only, in Lean and Isabelle, create a quick unfaithful set with the cheapest edits (T1 constant, T2
   relation, T3 negation) and certify them (Lean as now; Isabelle with Quickcheck/Nitpick plus `by eval`/`auto`).
3. Extract activations with 3–4 candidate encoders; fit the pilot's probe per language; measure (a) in-language
   AUROC, (b) zero-shot Lean→Isabelle transfer.
4. **Go/no-go:** continue if some encoder reaches in-language AUROC ≥ 0.85 in both languages and zero-shot transfer
   clearly above chance (≥ 0.70). If transfer is at chance for every encoder, report that and stop before phase 2.

### Phase 1: perturbation engine for Isabelle, then Rocq (3–4 weeks)

- Port `flp/lean_syntax.py` to Isabelle's outer and inner syntax (`lemma … assumes … shows …`, `⟹`, `⟶`, `∀`, `∃`,
  type annotations `::`). Preferably drive edits through Isabelle's own term structure via the server, not tokens.
- Port the same taxonomy (T1–T4 and EQ controls) so that every edit type means the same thing in each language;
  keep a mapping table edit-type → Lean edit → Isabelle edit → Rocq edit.
- Certification in Isabelle:
  - truth flip: prove the original (Sledgehammer, `auto`, Claude Code) and prove `¬ P'` (Nitpick finds the
    witness; reconstruct a proof with `by eval` or the instantiated statement);
  - still true: prove both, show non-interderivability as in the pilot;
  - equivalent rewrite: `lemma "P ⟷ P'" by auto/blast`.
  Counterexamples from Nitpick alone are recorded as evidence but are not certificates unless reconstructed.
- Same for Rocq afterwards (decision procedures `lia`, `nia`, `ring`; CoqHammer).
- Reuse the statement-integrity guard and the agentic prover loop from the pilot.

### Phase 2: per-language probes and plain transfer (2 weeks)

- Datasets per language: miniF2F (all languages) plus a larger single-language source (Lean-Workbook for Lean,
  MMA or Wu et al. for Isabelle, RocqStar-type corpora for Rocq).
- Problem-level split, with **the same miniF2F problems in the same split in every language** so that parallel
  versions never cross train and test.
- Per-language probe, shared hyperparameters (the FormalIn protocol). Full transfer matrix: train on A, test on B,
  for every pair.

### Phase 3: probes constrained to ignore the language (2–3 weeks)

All variants trained on Lean (and Isabelle), tested on the held-out language:

1. **Erase the language first.** LEACE-erase formal-language identity from the activations, then fit the probe.
   Simplest and closed-form; the baseline for the rest.
2. **Consistency on parallel pairs.** Add a penalty for different scores on the Lean and Isabelle versions of the
   same problem and edit (the same edit type applied to both parallel statements).
3. **Adversarial language-blind probe** (added by the user, 2026-12-04; the main variant). The linear probe is
   fine-tuned to do two things at once: predict the outcome (faithful or not), and leave the target language
   unpredictable.
   - Probe: a linear projection `z = W h` of the activation `h` (k dimensions; k = 1 is a single direction, k = 8–32
     a subspace), an outcome head `σ(aᵀz + b)`, and a language adversary `softmax(U z + c)` that tries to name
     the formal language from `z`.
   - Objective: `min over W, a` of `[ L_outcome(W, a) − λ · L_language(W, U*) ]`, where `U*` is the best adversary
     for the current `W`. Trained with a gradient-reversal layer between `z` and the adversary (Ganin et al.,
     2016) or with alternating updates; linear and small-MLP adversaries.
   - λ and k chosen without the test language: train on Lean and Isabelle, validate on held-out problems of both,
     pick the λ that keeps outcome AUROC within a set margin while language-ID AUROC on `z` is lowest. The third
     language is scored once.
   - Report the trade-off curve over λ: outcome AUROC against language-ID AUROC, in-language and on the held-out
     language.
   - Check afterwards with a fresh language classifier (linear and MLP) trained on the frozen `z`: an adversary
     that has been fooled during training is not proof that the language is gone.
4. **Invariance penalty.** IRM-style penalty with languages as environments, as a second route to the same goal.
5. **Shared subspace first.** Align Lean and Isabelle activations on parallel pairs (CCA or orthogonal Procrustes),
   fit the probe in the shared subspace.

Report each against the unconstrained probe on criteria 1–4. The constraint is only useful if it improves transfer
to the held-out language without losing in-language accuracy.

### Phase 4: causal tests (2 weeks)

- Patch the selected subspace from an Isabelle run into the parallel Lean run (and back) and measure whether the
  model's faithfulness judgement (its TRUE/FALSE answer when asked) follows the patched content.
- Steer along the direction and measure the same judgement, in every language, with random-direction controls.
- Compare with the "logical subspace" findings in the literature (section 6).

### Phase 5: breadth and the use case (optional, 2–4 weeks)

- Natural-language side: does the same direction flag pairs where the informal statement, not the formal one,
  was edited?
- First-order fragment (SMT-LIB) as a clean controlled setting with solver-certified labels.
- Code: Dafny/Verus specifications against natural-language intent (Verina, CLEVER).
- The real-world proof of concept from `new_plan/docs/NOTE_real_world_proof_of_concept.md`, now with
  agent-produced Isabelle and Lean formalizations.

**Total:** about 10–14 weeks to phase 4 for one person with agent support; phase 0 decides whether to continue
after one week.

---

## 5. Experiments and measures (summary)

| experiment | train | test | measure |
|---|---|---|---|
| E1 in-language | L | L (held-out problems) | AUROC, per kind (truth-flipping, still true, vs rewrites) |
| E2 transfer | Lean | Isabelle, Rocq | AUROC; drop from E1 |
| E3 constrained | Lean + Isabelle with a constraint (adversarial probe first; erasure, consistency, invariance penalty, shared subspace) | Rocq (never seen) | AUROC vs E1 on Rocq; language-ID AUROC on the projection, from a fresh classifier; trade-off curve over λ |
| E4 parallel consistency | any | parallel test pairs | correlation of scores; share of pairs with the same decision |
| E5 not-truth | any | still-true class; pair vs formal-alone | AUROC gap |
| E6 causal | – | patched / steered runs | change in the model's own faithfulness answer |
| Baselines | – | same rows | size-matched judges, ModernBERT/TF-IDF per language, formal-alone probe, surface features |

---

## 6. Literature review

**Autoformalization across languages.** Wu et al. (2022) showed LLMs can autoformalize competition problems into
Isabelle/HOL (25.3% perfectly translated) and released human Isabelle formalizations for 260 miniF2F problems.
miniF2F (Zheng et al., 2021) is the one benchmark formalized in Lean, Isabelle, HOL Light and Metamath. Jiang et al.
(MMA, NeurIPS 2024) built a 332K-pair Isabelle + Lean dataset and found that training on both languages improves
autoformalization in each, a behavioural hint that the languages share something the model can use. KELPS (2025)
generates parallel Lean, Rocq and Isabelle statements by rule. miniF2F was translated to Rocq with LLMs (478 of
488). Babel-formal (NeurIPS 2025) and ITPEval (2026) study translation between proof assistants; ITPEval notes that
type-checking alone overestimates semantic fidelity, the same point our pilot makes. **None of these looks at
internal representations.**

**Faithfulness checking.** FormalAlign (ICLR 2025) trains a model to score informal–formal alignment with a
contrastive loss; it is the closest behavioural competitor, but it is trained per language and evaluated mainly on
Lean data. Deterministic equivalence checks (BEq, the pilot's Lean-to-Lean check) are language-specific.

**Shared representations across languages and formats.** For natural languages there is causal evidence of
language-agnostic concept representations (Dumas et al., "Separating Tongue from Thought", ACL 2025), shared
grammatical features across languages (Brinkmann et al., 2025), and a more nuanced view in "Do Multilingual LLMs
Think in English?" (2025). Closest to this plan:

- **Format-agnostic reasoning subspaces** (Yuan & Su, 2026): a low-dimensional subspace shared by English, maths
  notation and Python in middle layers; patching works across English and maths but much less across English and
  code. This suggests formal languages may sit somewhere between, which is exactly what our experiment measures.
- **A shared logical subspace** between natural-language and symbolic views of reasoning (Fang, Thai & Lei, ACL
  2026), used for training-free steering.
- **Logical subspace in LLMs** (Kean & Boix-Adsera, 2026): low-rank subspaces whose ablation removes logical
  inference while sparing other abilities.
- **Truth directions**: Marks & Tegmark (2023) and Bürger et al. ("Truth is Universal", 2024) found general truth
  directions; later work finds their universality limited by layer, task and prompt (2025–2026 preprints). This is
  the confound of criterion 4: a cross-language direction could simply be a cross-language truth direction.
- **The Platonic representation hypothesis** (Huh et al., ICML 2024): representations converge across models and
  modalities; a cross-formal-language faithfulness direction would be a narrow, testable instance.

**Methods for invariance.** LEACE (Belrose et al., NeurIPS 2023) erases a concept linearly in closed form; INLP
(Ravfogel et al., 2020); IRM (Arjovsky et al., 2019); domain-adversarial training (Ganin et al., 2016). A 2026 short
paper warns that erasing a probe-readable attribute does not mean the model stops using it, which is why phase 4
tests causality directly.

**Assessment of novelty.** No published work, as far as these searches found, probes for formalization
faithfulness across proof assistants, or uses cross-formal-language invariance to isolate a logical signal. The
adjacent work (format-agnostic and logical subspaces) is from 2026, so the area is active and a competing paper is
plausible within a year.

---

## 7. Assessment of the plan

**Strengths.**

- The question is sharp and each part can fail on a pre-set test, so a negative result is still a result.
- Labels need no human and no cross-language check: each language certifies its own edits.
- The pilot already supplies the hardest components (perturbation design, certification logic, protocol, controls).
- Isabelle's Nitpick and Sledgehammer make certification easier than in Lean, not harder.

**Main risks, and what reduces them.**

1. **No good shared encoder** (high). The Lean specialists may not read Isabelle; general models may read neither
   well enough. Phase 0 tests this in a week. Fallback: report per-encoder results and the specialist-vs-general
   comparison, which FormalIn2 needs anyway.
2. **The shared direction is just truth** (high). The pilot already shows a strong formal-only signal. Criterion 4,
   the still-true class and the formal-alone control address it; plan the paper so that "a cross-language truth
   direction for formal statements" is still a reportable finding.
3. **Little parallel data** (medium). miniF2F has 488 problems; ITPEval and KELPS add more but one is small and the
   other synthetic. Since labels are per language, parallel data is needed only for consistency training and
   evaluation; single-language corpora carry the rest.
4. **Taxonomy not comparable across languages** (medium). An edit type may not mean the same thing in HOL and in
   dependent type theory (for example coercions, `nat` subtraction). Keep the mapping table and the expert review.
5. **Engineering time for Isabelle and Rocq tooling** (medium). Each new system took the Lean pilot about two days
   of tooling; budget a week each, with version drift in the datasets.
6. **Scope creep** (medium). This plan competes with writing up FormalIn and FormalIn2. Recommendation: run phase 0
   only after the FormalIn paper is drafted, and decide on the rest from its result.

**Rough odds (my judgement).** Phase 0 shows clearly above-chance Lean→Isabelle transfer: likely (~70%), because
truth-like and surface-independent signals already transfer across settings. Constrained probes beat
unconstrained ones on a held-out third language: uncertain (~35–45%). A causal, language-invariant direction that
also passes the not-truth test: unlikely but possible (~20%). The expected outcome is a solid paper on transfer and
its limits, with a chance at a striking one.

**Target venue if positive:** NeurIPS or ICLR main (interpretability plus formal methods); if mixed: ACL/EMNLP or a
MATH-AI / AI-for-Math workshop.

---

## 8. Sources

Autoformalization and data:
- [Wu et al., Autoformalization with Large Language Models (NeurIPS 2022)](https://arxiv.org/pdf/2205.12615)
- [Zheng et al., miniF2F: a cross-system benchmark](https://arxiv.org/pdf/2109.00110)
- [Jiang, Li & Jamnik, Multilingual Mathematical Autoformalization (MMA)](https://arxiv.org/pdf/2311.03755) and [NeurIPS 2024 version](https://proceedings.neurips.cc/paper_files/paper/2024/file/984de836e696ba653bbfbbbfce31d3bc-Paper-Conference.pdf)
- [MMA mirror on Hugging Face](https://huggingface.co/datasets/casey-martin/multilingual-mathematical-autoformalization)
- [KELPS: verified multi-language autoformalization](https://arxiv.org/pdf/2507.08665)
- [ITPEval: formal translation across interactive theorem provers](https://arxiv.org/pdf/2607.19407), [dataset](https://huggingface.co/datasets/jiayi005/ITPEval), [ICML listing](https://icml.cc/virtual/2026/82620)
- [Babel-formal: Lean–Rocq proof translation (NeurIPS 2025)](https://neurips.cc/virtual/2025/131109)
- [miniF2F in Rocq](https://arxiv.org/html/2503.04763v2)
- [Autoformalization in the Wild (Isabelle/HOL definitions)](https://arxiv.org/pdf/2502.12065)
- [Llemma: an open language model for mathematics](https://arxiv.org/pdf/2310.10631)
- [Evaluating autoformalization robustness via paraphrasing](https://arxiv.org/pdf/2511.12784)
- [SMAD / Informath multilingual corpus (Dedukti, Agda, Rocq, Lean)](https://scml.risc.jku.at/pub_service/download/scml_1/1.pdf)

Faithfulness and provers:
- [FormalAlign (ICLR 2025)](https://arxiv.org/pdf/2410.10135)
- [Thor](https://arxiv.org/pdf/2205.10893), [Baldur](https://arxiv.org/pdf/2303.04910), [DeepSeek-Prover](https://arxiv.org/pdf/2405.14333), [IsabeLLM](https://arxiv.org/pdf/2606.18098)
- [isabelle-client (Python)](https://pypi.org/project/isabelle-client/)

Shared and logical representations:
- [Separating Tongue from Thought (ACL 2025)](https://arxiv.org/pdf/2411.08745)
- [LLMs share representations of latent grammatical concepts](https://arxiv.org/pdf/2501.06346)
- [Do Multilingual LLMs Think in English?](https://arxiv.org/pdf/2502.15603)
- [Beyond Language: Format-Agnostic Reasoning Subspaces](https://arxiv.org/pdf/2605.09496)
- [Discovering a Shared Logical Subspace (ACL 2026)](https://arxiv.org/pdf/2604.19716)
- [Logical subspace in LLMs](https://arxiv.org/pdf/2609.32907)
- [Probing the Geometry of Truth: consistency across logical transformations](https://arxiv.org/pdf/2506.00823)
- [Testing the Limits of Truth Directions](https://arxiv.org/pdf/2604.03754)
- Marks & Tegmark, The Geometry of Truth (arXiv 2310.06824); Bürger et al., Truth is Universal (arXiv 2407.12831); Huh et al., The Platonic Representation Hypothesis (arXiv 2405.07987)

Invariance methods:
- [LEACE (NeurIPS 2023)](https://arxiv.org/html/2306.03819v4)
- [The Medium Is Not the Message: erasing confounds in embeddings](https://arxiv.org/html/2507.01234v3)
- [Erasure is not benefit (AACL 2026)](https://aclanthology.org/2026.aacl-short.21.pdf)
- Ravfogel et al., INLP (ACL 2020); Arjovsky et al., Invariant Risk Minimization (arXiv 1907.02893); Ganin et al., Domain-Adversarial Training (JMLR 2016)

Several 2026 sources were read only through abstracts and listings; their claims should be checked in the full
papers before citing.
