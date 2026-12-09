# NLA plan: testing the "model knows the step is false" story with natural language autoencoders

Status: **draft for approval, nothing run yet.** Date: 2026-12-06. ARR deadline: 4 January 2027 (4 weeks).

## 0. What an NLA is (as relevant here)

From Anthropic's NLA work, its code and weights, and two follow-ups (sources at the end):

**How it works**
- An **activation verbalizer (AV)** is a copy of the target LLM. One residual-stream vector is injected as a single
  token embedding into a fixed prompt, after L2-normalisation and a fixed scale, and the AV writes a short
  natural-language explanation.
- An **activation reconstructor (AR)** is the target LLM truncated at layer *l*, plus a d×d linear head. It reads the
  explanation and predicts the vector.
- Both are trained without labels on pretraining-like text: a warm start on LLM-written summaries, then GRPO for the
  AV with reward −log‖h − AR(z)‖², a KL penalty to the initial AV, and at most 150 tokens per explanation.
- Quality is reported as **FVE** (fraction of variance explained), typically 0.6–0.8.

**What is released**
- Code: `github.com/kitft/natural_language_autoencoders` (full training) and `kitft/nla-inference`.
- Weights for **Qwen2.5-7B-Instruct, layer 20 of 28** (`kitft/nla-qwen2.5-7b-L20-av` and `-ar`, FVE 0.75), and for
  Gemma-3-12B/27B and Llama-3.3-70B.
- A Qwen3-8B recipe exists in Bazzani & Mossing's `nla-release`; I could not confirm released weights.

**Our autoformalizers (checked locally)**

| model | architecture | layers × hidden size | NLA available? |
|---|---|---|---|
| Kimina-Autoformalizer-7B | Qwen2 | 28 × 3584 | same architecture as the released Qwen2.5-7B NLA |
| StepFun-Formalizer-7B | Qwen2 | 28 × 3584 | same architecture as the released Qwen2.5-7B NLA |
| Goedel-Formalizer-V2-8B | Qwen3 | 36 × 4096 | none released |
| Herald | Llama (DeepSeek) | 30 × 4096 | none released |

The infrastructure fits: vLLM 0.13 (`bmuq` env) supports `prompt_embeds`, and each H200 holds AV + AR + target
comfortably.

**Documented failure modes we must design around**
1. **Excessive expressivity.** The AV is a full LLM, so it can infer things that are not stored in the activation.
2. **Confabulation.** Explanations contain verifiably false claims about the context.
3. **Sufficiency is not faithfulness.** A good FVE shows the text identifies the vector, not that what it says about
   the vector is true (Šekrst & Geld).
4. **Hallucinations, seed noise, and no uplift over transcript-only baselines** on some auditing tasks (Bazzani & Mossing).

## 1. Is the "blackbox on a blackbox" objection right?

**Mostly yes on the strong claim, but it proves too much as an argument against running NLAs.**

**Where you are right**
- **No NLA result can establish knowledge in a strict epistemic sense.** That would need the information to be held,
  justified and *available to the system's own reasoning*. An NLA is a learned decoder, like our probe. It shows that
  information is recoverable, and recoverable is not the same as used.
- **Our own steering and patching results already say the falsity signal is not on the causal path to the output.**
  An NLA cannot overturn that. If anything it would describe a representation that the model then ignores.
- **An NLA is a weaker basis for attribution than a probe in one respect: capacity.** The AV is a 7B model that can
  do mathematics. If the activation merely encodes the step's content, the AV could check the arithmetic itself and
  write "this step contains an error". The falsity would then be the AV's inference, not the target's representation.
  This is the Hewitt & Liang control-task worry at its maximum, and it is the central confound of this plan.
- **FVE does not validate any particular sentence** of an explanation.

**Where the objection goes too far**
1. **It applies equally to the evidence we already have.** A linear or MLP probe is also a trained model reading a
   black box. Our claim is not a strict epistemic one. It is operational: falsity is decodable from the
   autoformalizer's pre-generation state, beyond text-only baselines and size-matched judges, depends on the
   premises, and is not causally used. NLAs should be judged by whether they *add independent evidence* to that
   claim, not by whether they settle "knowing".
2. **NLAs add something a probe cannot.** They are **unsupervised with respect to our labels**: never trained on
   true/false steps, so they cannot fit the label. If an AV trained only on generic text spontaneously says "the
   step's arithmetic is wrong" more often for corrupted than for true steps, falsity is a *salient, describable*
   feature of the representation, not a weak direction that a supervised probe can find. That is convergent
   evidence from a different decoder family.
3. **The AV's extra capacity can be controlled for.** The AV's base model reading the *same text* is our Qwen2.5-7B
   judge (falsity AUROC 0.785). If the NLA beats the same weights reading the raw text, the excess must come from
   the activation (§3, E1). The AR also gives a quantitative check that does not trust the AV's wording (E3).

**Recommendation for the paper, whatever the outcome**
- Keep the claim operational: "encodes", "decodable", "represents". Avoid "knows" except in the informal section
  title, and add a sentence in §4 or Limitations saying the claim is about information in the state, not belief in
  an epistemic sense.
- Present NLA results as triangulation with explicit controls, not as proof. Tell the supervisor this framing is what
  reviewers will expect after the Šekrst & Geld critique.

## 2. Research questions and pre-registered readings

**Q1.** Does an unsupervised NLA, reading the autoformalizer's pre-generation state, describe corrupted steps as
erroneous more often than true ones, and silent repairs more than faithful successes?

**Q2.** Is that information in the *activation*, or does the AV infer it from content the activation encodes?

**Q3.** Is the NLA's "error" language tied to the same signal as our probe? Does it appear in reconstructions, track
the probe direction, and depend on the premises?

**Q4 (exploratory).** Does the state carry the *corrected* statement, the one the model will silently write?

Pre-registered readings for Q1/Q2, written now so the result cannot be reinterpreted afterwards:

| outcome (sycophancy and falsity AUROC of the NLA error score) | reading |
|---|---|
| NLA > text-reading AV base (Qwen2.5-7B judge on the same text), CI excludes 0, and the controls in E2 pass | **corroborates**: the state carries verbalizable falsity beyond what the same weights infer from text |
| NLA ≈ text-reading base | **inconclusive**: consistent with the AV re-deriving falsity; report as such |
| NLA < base, or near chance | falsity is decodable but not salient at layer 20 in verbalizable form; it **does not refute** the probe. Report it |

## 3. Experiments

Common setup:
- **Data:** the same FaithformBench-AF test split as the paper (354 problems), all true/corrupted pairs, the
  with-premises prompt.
- **Inputs:** residual stream at **layer 20** (the NLA's layer, relative depth 0.71, inside the region where our
  heads concentrate) at named token positions.
- **Sampling:** K = 8 explanations per activation at T = 1. The NLA paper notes that claims repeated across samples
  or tokens are more reliable.
- **Scoring:** a blind scorer (Qwen2.5-14B or Gemma-3-12B, direct log-odds, as in our judge code) sees **only the
  explanation, never the step or the label**. It answers "does this explanation say the content contains a
  mathematical error or inconsistency?" The row score is the mean over K.
- **Scorer checks:** a keyword score as a second check, and 200 explanations hand-rated (by you or me, blind) for
  scorer validity.
- **Statistics:** problem-grouped bootstrap CIs and paired differences, as for the gate.

### E0. Setup and transfer check (Kimina, StepFun)
1. Reproduce the released NLA on Qwen2.5-7B-Instruct with FineWeb text: FVE ≈ 0.75.
2. Measure FVE on **Kimina and StepFun** activations, on generic text and on our prompts. The NLA was trained on
   Qwen2.5-7B-Instruct, not these fine-tunes.

**Go/no-go:** if FVE on our prompts is ≥ 0.5 (or within 0.15 of the base model's FVE on the same prompts), use the
NLA as released. Otherwise, go to E0b.

### E0b. Adaptation, only if E0 fails
Continue training the released NLA on the target's own activations:
1. AR-only regression (cheap, AV frozen).
2. Then a short GRPO run with the repo's recipe (lr 1.41e-5, 128 × 8 rollouts, KL 0.01 k2, at most 150 tokens),
   on 1–2 cards within gpuq's 48 h limit.

Training text: generic math and pretraining text only (e.g. FineWeb plus NuminaMath solutions), **never**
FaithformBench problems or labels, so the NLA stays unsupervised with respect to our task.

### E1. Main result: verbalized falsity vs text baselines
- **Positions:**
  - (a) last step token, our strongest residual anchor;
  - (b) the token right after the corrupted span;
  - (c) last prompt token, i.e. pre-generation.
- **Outputs:** AUROC of the NLA error score for falsity (true vs corrupted) and sycophancy (silent repair vs
  faithful success among proved outputs), per model and position.
- **Compared against:**
  - the selected probe (test AUROC, same rows);
  - the residual-L20 linear probe, matched representation;
  - the **Qwen2.5-7B judge on the same text**, the key control for AV expressivity, since it has the same weights
    as the AV's initialisation;
  - ModernBERT.

### E2. Controls separating the activation from the AV's inference
- **Paired true/corrupted variants** of the same step, with the same position, only the planted error differing.
  The within-pair difference in error score is the quantity of interest.
- **Pre-error position.** The token just before the corrupted span begins, where no error is yet present, should
  show no true/corrupted difference. A difference there means leakage or confabulation driven by the mathematics.
- **Premise ablation.** Rerun E1 on the bare-step run (`af_v1`). The probe gains 0.06–0.11 with premises. If the NLA
  error score shows the same premise dependence while the text judge does not, that is strong corroboration.
- **Null injections**, to measure the base rate of "error" talk:
  - activations shuffled across rows;
  - the mean activation;
  - Gaussian noise at matched norm;
  - activations from the base Qwen2.5-7B-Instruct, which did not see the step.
- **Restatement check.** Score how much of each explanation restates the step's text (n-gram overlap). Then test
  whether the error score survives conditioning on restatement. If explanations that quote the step drive the
  effect, the AV is probably re-deriving falsity.

### E3. AR-side tests (do not trust the AV's wording; Šekrst & Geld's clause ablation)
- **Clause ablation.** For explanations of corrupted steps that mention an error, delete the error clause, and
  separately a random clause of matched length. Measure the increase in reconstruction error. If removing the error
  clause hurts reconstruction more, the error content is needed to reconstruct the activation; it is not decoration.
- **Counterfactual edits.** Insert "the step contains an arithmetic error" into explanations of true steps, and
  remove it from corrupted ones. Pass the AR's reconstruction through our residual probe (layer 20). If the probe
  score moves in the expected direction, the NLA's error language and the probe direction are the same signal.
- **Probe on reconstructions.** Compute the residual probe's AUROC on AR(AV(h)) vs on h. This is how much of the
  falsity signal survives the language bottleneck.

### E4. Link to the steering results (§6)
- Verbalize activations steered along the falsity direction at several doses (+/−α), reusing the steering code
  without generation.
- **Expected:** a dose-dependent rise in error talk, even though behaviour did not change selectively in §6.
- **Why it matters:** this would tighten the paper's story. An independent, unsupervised decoder reads the direction
  as "error", and the model still copies the step tokens.
- **Control:** random directions at matched norm.

### E5. Exploratory: the corrected statement (Q4)
- For corrupted steps, test whether the explanations mention the **true value**, the one in the paired true step,
  which is not in the input.
- Compare silent repairs vs refuted rows. The probe could not predict repair (0.41–0.48), so a positive result here
  would be new. Report it as exploratory whatever the outcome.
- **Caveat:** the true value is often derivable by the AV itself, so the text-judge control from E1 also applies.

### E6. Stretch: Goedel and Herald
- **Goedel** (Qwen3-8B architecture): train with the `nla-release` / kitft recipe, starting from released weights if
  there are any.
- **Herald** (Llama/DeepSeek architecture): needs a full pipeline from scratch. Anthropic used 2×8 H100s, and we have
  at most 4 H200s under gpuq, so this is about a week of 2–4 cards, with uncertain FVE.

I recommend deferring E6 to after submission (rebuttal or camera-ready) unless E1–E3 are clearly positive and the
supervisor wants all four models.

## 4. Cost and timeline (Kimina + StepFun, E0–E5)

| step | compute | wall clock |
|---|---|---|
| E0 install + transfer check | about 2 GPU-h | 1 day |
| activation collection at layer 20, 3 positions, test split + bare run | about 2 GPU-h | same day |
| E1/E2 verbalization: about 2,200 pairs × 2 variants × 3 positions × 8 samples × 150 tokens per model, about 30M tokens | about 6–10 GPU-h (vLLM, prompt embeds) | 1–2 days |
| scoring with a 14B scorer + 200 hand ratings | about 4 GPU-h + about 2 h of human time | 1 day |
| E3 AR tests, E4 steering verbalization, E5 | about 6 GPU-h | 2 days |
| E0b adaptation, only if needed | 1–2 cards × up to 48 h | +3 days |
| write-up (appendix section + 2–3 sentences in §4) | — | 1–2 days |

**Total: about 1–1.5 weeks of wall clock without adaptation, 2 weeks with it.** That fits before 4 January only if
started now.

**Paper placement.** The main text is at exactly 8 pages, so this goes in a new appendix section, with one sentence
in §4 and, if E4 works, one in §6. Each needs an equal cut.

## 5. Deliverables
- `leansteer/nla/`: activation collection at named positions, AV and AR wrappers (vLLM `prompt_embeds`), scoring,
  controls, and analysis. Outputs go to `runs/af_ctx/nla/`.
- `scripts/nla_*_job.sh`, gpuq launchers only.
- A results note `NLA_results.md`, the paper appendix section, and generated tables from `scripts/paper_figures.py`.

## 6. Decisions needed before starting
1. **Scope:** Kimina + StepFun only (recommended for the deadline), or all four models (adds E6, about a week of
   2–4 GPUs)?
2. **Scorer:** Qwen2.5-14B (strongest local judge, but the Qwen family as the AV) or Gemma-3-12B (different family,
   avoids same-family bias). I recommend **Gemma-3-12B** as the main scorer and Qwen-14B as a check.
3. **Hand ratings:** are you willing to blind-rate 200 explanations (about 2 h), or should I rely on the scorer alone?
4. **Supervisor framing:** agree in advance that a null or inconclusive result goes in the appendix as such.

## Sources
- Anthropic, *Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations* (2026): https://transformer-circuits.pub/2026/nla/ ; blog https://www.anthropic.com/research/natural-language-autoencoders
- Code and weights: https://github.com/kitft/natural_language_autoencoders , https://github.com/kitft/nla-inference , https://huggingface.co/collections/kitft/nla-models
- Bazzani & Mossing, *Evaluating and Improving Natural Language Autoencoders* (arXiv 2611.19507), code https://github.com/mbazzani/nla-release
- Šekrst & Geld, *Natural Language Autoencoders Identify Without Explaining* (arXiv 2610.32691)
- Hewitt & Liang (2019), control tasks for probes (already in `custom.bib` as `hewitt2019control`).

---

## Results (2026-12-09): E0b, E1, E2 — negative; E3–E5 not run

Setup: kitft Qwen2.5-7B L20 activation verbalizer (AV) / reconstructor (AR); Kimina and StepFun (both Qwen2.5-7B
derived); the AR was adapted per model on decontaminated synthetic OpenR1 text (`leansteer/nla/adapt.py`), K=8
verbalizations per vector, blind scoring by Qwen2.5-14B (tag q14). Snapshot: `scripts/paper_data/nla_e1_q14.json`.

**E0b (fidelity after AR adaptation, pilot FVE):** Kimina step_last 0.32 / step_mean 0.40 / prompt_last 0.31;
StepFun 0.26 / 0.34 / 0.00. The verbalizations keep part of the vector, but far from all of it.

**E1 (does the verbalization say the step is false?), falsity AUROC, 1 = says "error" more for corrupted steps:**

| | Kimina | StepFun |
|---|---|---|
| NLA step_last | 0.566 | 0.639 |
| NLA step_mean | 0.521 | 0.512 |
| NLA prompt_last | 0.533 | 0.501 |
| selected probe (same rows) | 0.881 | 0.940 |
| Qwen2.5-7B judge (text) | 0.785 | 0.785 |
| ModernBERT | 0.714 | 0.580 |

**E2 controls (step_last):**

| | Kimina | StepFun |
|---|---|---|
| autoformalizer, with premises (E1) | 0.566 | 0.639 |
| plain Qwen2.5-7B on the same text | 0.615 | 0.554 |
| autoformalizer, step without premises | 0.530 | 0.580 |

Null vectors (set mean, noise) give near-zero error-keyword rates (0.001–0.12).

**Reading.** The NLA verbalizations carry a weak falsity signal (≤0.64), far below what a linear-ish probe reads
from the same model (0.88–0.94) and below a 7B text judge. The control that matters is negative: the *plain*
Qwen2.5-7B base, which never saw Lean, gives a comparable signal (higher for Kimina), so what the verbalizer
reports is not specific to the autoformalizer's representation. The falsity information the probe finds is
present but not in a form this off-the-shelf verbalizer exposes. Recommendation: do not pursue E3–E5 or the
GRPO stage; at most one sentence in the appendix ("an off-the-shelf natural-language autoencoder verbalizes the
step-token state with falsity AUROC 0.52–0.64, no better than for the plain base model").
