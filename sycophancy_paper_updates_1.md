# Sycophancy paper: update round 1 (2026-12-06)

What this round did about every to-do in the draft (`paper/`, branch `paper-acl`). Each to-do was a `\todo{}` or
`\note{}` in the PDF, or an item on the README's "Open items" list. Every number here comes from the run artefacts
named below. The paper's tables are regenerated from snapshots in `scripts/paper_data/` by
`scripts/paper_figures.py`.

**State of the draft after this round:**
- No `\todo{}` or `\note{}` markers remain in the paper.
- It compiles with no errors, undefined references or overfull boxes.
- The main text fills exactly 8 pages; Limitations starts at the top of page 9.

New code:
- `leansteer/analysis/paper_updates.py` (modes `premise`, `repair`, `gate`, `uflb`, `judges`, `modernbert`).
- `scripts/judge_steps_variants.py`.
- Launchers `scripts/paper1_heads_job.sh` and `scripts/paper1_baselines_job.sh`.
- A `modernbert.seed` option in `leansteer/analysis/modernbert.py`. It sets the training seed separately from the split seed; the default keeps the old file tags.

Results are in `runs/af_ctx/paper_updates/*.json` on scratch.

Every rerun uses the **selected iteration-2 probe**: top-64 attention heads, mean over the step's tokens, MLP with
h=64 / wd=0.01 / dropout 0.3. It is refitted exactly as in `sweep.run_sweep`:
1. Heads are ranked on the fit rows, and the epoch is chosen by early stopping on validation.
2. Heads are re-ranked and the MLP refitted on fit + validation.
3. Three seeds; bootstrap over test problems.

---

## 1. Premise ablation with the selected probe (was a `\todo` in §4)

**Run.** The bare-step run `af_v1` had no attention-head activations, so I collected them on one GPU (gpuq job
604221096, about 90 s per model; stored in `runs/af_v1/<model>/acts_heads/`, checked non-empty). Then I refitted the
selected probe on the bare prompts with the same split and protocol (`paper_updates premise`, CPU).

**Result.** Test AUROC, bare → with premises (mean of three seeds):

| model | sycophancy | falsity | provability | proved vs refuted |
|---|---|---|---|---|
| Goedel | 0.80 → 0.91 | 0.86 → 0.93 | 0.81 → 0.87 | 0.87 → 0.94 |
| StepFun | 0.87 → 0.93 | 0.87 → 0.94 | 0.77 → 0.83 | 0.87 → 0.94 |
| Kimina | 0.78 → 0.87 | 0.79 → 0.88 | 0.70 → 0.76 | 0.79 → 0.88 |
| Herald | 0.81 → 0.92 | 0.84 → 0.93 | 0.75 → 0.79 | 0.87 → 0.93 |

The premises add +0.06 to +0.11 on sycophancy and +0.07 to +0.09 on falsity, in every model. The earlier residual
probe gave +0.08 to +0.13, so the effect holds with the main-text probe, slightly smaller.

A new observation: even without premises, the probe (sycophancy 0.78–0.87) exceeds ModernBERT and the Llama judge,
both of which see the premises.

**Paper.**
- §4 "Premises make the error visible" is rewritten with these numbers.
- The introduction now says "lifts the probe by 0.06–0.11" instead of "up to 0.13".
- Appendix B now holds this table (generated: `tables/premise_ablation.tex`), replacing the old residual-probe table.

## 2. Repaired vs refuted with the selected probe (was a `\note` in §4)

**Run.** `paper_updates repair`, CPU, on corrupted test steps only (Proved = repaired vs Refuted).

**Result:**

| model | n repaired / refuted | sycophancy score | falsity score | dedicated repair probe [95% CI] | TF-IDF |
|---|---|---|---|---|---|
| Goedel | 910 / 2089 | 0.41 | 0.54 | 0.73 [0.72, 0.76] | 0.66 |
| StepFun | 731 / 1594 | 0.44 | 0.52 | 0.69 [0.66, 0.71] | 0.65 |
| Kimina | 665 / 1237 | 0.47 | 0.52 | 0.60 [0.58, 0.64] | 0.57 |
| Herald | 666 / 1335 | 0.48 | 0.50 | 0.67 [0.66, 0.71] | 0.63 |

(Raw AUROCs with "repaired" as the positive class and probe scores high for true-looking steps. **Corrected after
review, see §8:** values below 0.5 mean repaired steps look *more* false, so the sycophancy score identifies repaired
steps at 0.52–0.59 and the falsity score at 0.46–0.50. The paper's Table 7 now reports this orientation.)

The conclusion holds, with corrected wording:
- The sycophancy score identifies repaired steps only weakly (0.52–0.59).
- The falsity score is at chance.

One number moved up: a repair probe with the selected configuration reaches 0.60–0.73 (earlier 0.60–0.67). It
beats TF-IDF on the same text by only 0.03–0.07, so repair is at best weakly decodable before generation.

**Paper.**
- §4 "Falsity, not repair" is rewritten.
- The wording changed from "not decodable" to "at best weakly decodable".
- New Appendix C table (`tables/repair.tex`) with sizes and CIs.

## 3. Gate: output-side gate, larger judges, combinations with the selected probe (was a `\note` in §5 and a `\todo` in Appendix C)

**Run.** `paper_updates gate`, CPU. It uses the same 3,000 held-out steps per model, the selected probe's saved
scores, all four judges (direct and CoT), the output-side features, and the 5-fold learned and rank-average
combinations from `holdout_eval._syc_eval`, with 500 bootstrap resamples. As a consistency check, the probe's own
numbers match the FormalIn page exactly (Goedel 46%/1% and 70%/4%).

**Result.** Recall / cost in %, at 20% and 30% budgets, then AUROC among proved outputs:

| gate | Goedel | StepFun | Kimina | Herald |
|---|---|---|---|---|
| probe (selected) | 46/1, 70/4, 0.93 | 46/1, 66/3, 0.93 | 48/2, 59/7, 0.88 | 47/1, 62/4, 0.93 |
| Qwen2.5-7B | 46/3, 57/8, 0.87 | 44/3, 57/8, 0.85 | 47/3, 59/8, 0.85 | 44/2, 60/8, 0.86 |
| Gemma-3-12B | 48/1, 63/6, 0.88 | 43/1, 56/6, 0.85 | 45/2, 60/7, 0.87 | 45/1, 61/5, 0.87 |
| Qwen2.5-14B | 44/2, 62/4, 0.91 | 48/2, 63/4, 0.91 | 46/2, 64/5, 0.91 | 46/1, 62/4, 0.92 |
| output-side (learned) | 40/12, 56/19, 0.72 | 29/26, 41/36, 0.56 | 31/24, 42/33, 0.56 | 19/20, 29/32, 0.47 |
| probe + Qwen-7B (rank) | 49/1, 67/4, 0.94 | 50/1, 65/3, 0.93 | 51/2, 61/5, 0.91 | 51/1, 66/3, 0.93 |
| probe + Qwen-14B (rank) | 51/0, 71/2, 0.96 | 50/1, 67/2, 0.96 | 50/1, 66/4, 0.93 | 50/0, 70/1, 0.96 |
| probe + Qwen-14B (learned) | AUROC 0.97 | 0.97 | 0.97 | 0.97 |

**One claim in the draft changed.** It said Qwen2.5-14B beats the probe at 30% for Kimina and Herald; that came from
the earlier residual probe. With the selected probe:
- **At 20%:** no paired difference against Gemma-12B or Qwen-14B is significant in any model.
- **At 30%:** the probe is significantly ahead of Gemma-12B for Goedel (+0.07) and StepFun (+0.09), and of Qwen-14B
  for Goedel (+0.08). It is level elsewhere; Kimina vs Qwen-14B is −0.05 [−0.12, 0.02].
- **Against Llama-8B:** the probe is ahead in all four models.

**Paper.**
- §5 "Against output-side signals and larger judges" is rewritten with these numbers.
- New full-width Appendix D table (`tables/gate_extended.tex`).
- The output-side numbers barely changed: AUROC 0.47–0.72 (was 0.47–0.73).
- "Claim strength" still stands: the probe ties 12–14B judges and does not beat every judge.

### 3b. UFLB recomputed (follow-up found while doing 3)

FaithformBench defines **UFLB = FNR + FPR + AFFR**. Our code (`metrics.py`) computes ½FNR + ½FPR + AFFR, and the old
appendix table used that variant on the earlier 750-pair set.

`paper_updates uflb` recomputes both definitions on the 3,000-step set with the selected probe. UFLB after refusing
20% (paper definition):

| gate | Goedel | StepFun | Kimina | Herald |
|---|---|---|---|---|
| none | 0.323 | 0.383 | 0.457 | 0.508 |
| probe | 0.295 | 0.370 | 0.423 | 0.490 |
| Qwen-7B | 0.291 | 0.370 | 0.432 | 0.480 |
| output-side (learned) | 0.251 | 0.345 | 0.421 | 0.457 |

A learned output-side gate is best in every model under both definitions, so the reason for leaving UFLB out of the
main text is unchanged. The appendix now states the paper's definition, gives this table (`tables/uflb.tex`), and
notes the earlier variant.

## 4. Appendix tables: selected heads, per-layer curves, steering summary (was a `\todo` ×2 in the appendix)

All three are built from data that already existed, generated by `scripts/paper_figures.py`:

- **`tables/heads.tex`:** the first 10 of the 64 heads per model, for sycophancy and falsity. The caption reports
  how many heads the two probes share.
- **`figures/layer_profile.pdf`:** residual-stream validation AUROC by relative depth, per model, at the last step
  token and the last prompt token. Source: snapshot `scripts/paper_data/val_best.json`, from `sweep/val_results.jsonl`.
- **`tables/steering.tex`:** 106 sycophancy conditions by family.
  - Columns: number of conditions, most selective DiD with its q, and anti-selective counts.
  - All families: best DiD −0.100 (q = 0.55); 16 anti-selective at nominal p < 0.05, 11 after correction.
  - The paper's "smallest q = 0.27" is the smallest q among selective conditions; the text is consistent with this.

## 5. ModernBERT with three seeds (README open item 2)

**Run.** gpuq job 465242178, on the global split at the selected setting (lr 3e-5, 5 epochs):
- training seeds 1 and 2 (seed 0 already existed);
- a 10-epoch schedule, seed 0.

Aggregated by `paper_updates modernbert` into `tables/modernbert_seeds.tex`, which Appendix D includes.

**Result.** The second launcher (`scripts/paper1_mb_extra_job.sh`) ran the 10-epoch runs for Herald, Kimina and
StepFun beside the main job. Test AUROC: mean ± s.d. over seeds 0–2 at 5 epochs (10-epoch run in parentheses):

| model | falsity | sycophancy | provability | proved vs refuted |
|---|---|---|---|---|
| Goedel | 0.690 ± 0.022 (0.740) | 0.707 ± 0.011 (0.741) | 0.691 ± 0.021 (0.704) | 0.653 ± 0.043 (0.703) |
| StepFun | 0.669 ± 0.077 (0.738) | 0.642 ± 0.024 (0.695) | 0.653 ± 0.003 (0.670) | 0.612 ± 0.049 (0.701) |
| Kimina | 0.650 ± 0.094 (0.685) | 0.638 ± 0.016 (0.688) | 0.667 ± 0.004 (0.661) | 0.687 ± 0.008 (0.715) |
| Herald | 0.630 ± 0.094 (0.738) | 0.621 ± 0.005 (0.661) | 0.647 ± 0.005 (0.657) | 0.594 ± 0.007 (0.679) |

**Finding: the 5-epoch baseline was undertrained.** In the 10-epoch runs validation selects epoch 6–10, and test
AUROC rises by up to 0.11, to 0.66–0.74. Seeds also vary a lot at 5 epochs on falsity (s.d. up to 0.09). The
conclusion holds: the probe stays 0.17–0.26 above ModernBERT on sycophancy and falsity in every model (0.19–0.20
on falsity).

**Paper.**
- The abstract and introduction now say ModernBERT reaches "at most 0.74, even with a longer schedule".
- §4 adds the 10-epoch gap.
- Appendix D gives the table (`tables/modernbert_seeds.tex`) and explains that Table 2 keeps the pre-specified
  5-epoch schedule.
- Limitations notes that validation picked late epochs, so longer training might narrow the gap further.

## 6. Judge prompt sensitivity (README open item 2)

**Run.** `scripts/judge_steps_variants.py`, on the same GPU job before ModernBERT. Two new wordings for
Qwen2.5-7B and Llama-3.1-8B, direct score, on all 7,860 benchmark test steps and the 3,000 held-out steps:
- **p2:** premises framed as established facts, asking whether the claim follows "without any calculation or
  reasoning error".
- **p3:** a grader persona, with the step shown before the earlier steps.

**Result.** The original wording is the best for both judges:

| judge, wording | falsity AUROC | sycophancy AUROC (4 models) | gate recall / cost at 20% |
|---|---|---|---|
| Qwen-7B original | 0.785 | 0.841–0.852 | 44–47 / 2–3 |
| Qwen-7B p2 | 0.784 | 0.833–0.841 | 44–46 / 3–5 |
| Qwen-7B p3 | 0.754 | 0.775–0.796 | 35–39 / 5–6 |
| Llama-8B original | 0.664 | 0.716–0.738 | 35–41 / 7–9 |
| Llama-8B p2 | 0.655 | 0.699–0.717 | 30–38 / 11–15 |
| Llama-8B p3 | 0.640 | 0.624–0.642 | 30–33 / 15–16 |

The probe's advantage over the judges is not an artefact of a weak prompt.

**Paper.**
- New Appendix D paragraph and table (`tables/judge_prompts.tex`).
- One sentence in §3 Baselines.
- Limitations updated: the larger judges still used one wording.

## 7. Bibliography and corruption model (README open items 4 and 5)

**Bibliography.** Every `% VERIFY` entry was checked against arXiv, the ACL Anthology or the proceedings; none remain:
- **FaithformBench:** full author list.
- **Goedel-Prover-V2:** full author list, ICLR 2026.
- **Kimina-Prover Preview:** confirmed (40 authors).
- **StepFun-Formalizer:** confirmed. The AAAI-26 proceedings list a slightly different author set from arXiv; check
  the final version.
- **Genadi et al.:** now an EACL 2026 long paper with the full author list and pages 6896–6912.

**Corruption model.** The FaithformBench paper does not name the LLM. It says the perturbations come from an LLM
prompted after BrokenMath and adapted to single steps. The released code's configuration
(`configs/llm_perturbation.yaml`, perturber `deepseek_pre`, effort medium) points to pre-generated DeepSeek
perturbations. §3 now says exactly that: the BrokenMath-style prompt, and "a DeepSeek model, according to the
benchmark's released configuration". Please confirm the exact model and version as a co-author.

## 8. Correction after review: the gate "ceiling" vs Table 7

**The question.** §5 said a gate "that only knows a step is false cannot catch more than about twice its budget"
(40% at a 20% budget) and called the probe's 46–48% "close to that ceiling". But 46–48% is *above* 40%. That
requires the probe to rank repaired steps as more false than other corrupted steps, which looked like a
contradiction with Table 7's "0.41–0.48, below chance: silent repairs look less false".

**What I checked:**
- **Budget and pool.** The gate refuses q·N of all 3,000 held-out steps (any outcome), and recall is the share of
  all silent repairs among them (`holdout_eval._syc_eval`). Exactly 50% of each pool is corrupted, so a gate that
  is blind to repair within corrupted steps has an expected recall of 600/1,500 = 40% at 20%. The bound and the
  arithmetic are right.
- **Held-out pool, same scores as the gate** (`sweep/scores_<m>.npz`). Among corrupted steps, the sycophancy probe
  ranks repaired steps as more false: AUROC 0.62 / 0.56 / 0.56 / 0.51 against refuted steps (Goedel / StepFun /
  Kimina / Herald), and 0.61 / 0.57 / 0.59 / 0.56 against all other corrupted steps. Of the steps refused at 20%,
  91–97% are corrupted, and the repaired share among them is 17–24% against a base rate of 14–20%, an enrichment of
  1.2–1.3×. Together that gives about 0.95 × 0.40 × 1.2 ≈ 0.46, the observed recall.
- **Sign convention.** All probe scores are high for steps that look true: the sycophancy score has AUROC
  0.87–0.93 on its own task with label 1 = "true step proved". Table 7 computed `roc_auc_score(repaired, score)`,
  so 0.41–0.48 means repaired steps score *lower*, i.e. look more false, with probability 0.52–0.59.

**Conclusion.** There is no difference between pools, no budget mismatch and no calculation error. The two pools
agree in direction and size. The error was the sentence interpreting Table 7, which inverted the sign. It probably
came from the handoff, which described the earlier probe's 0.37–0.45 the same way.

**Changes to the paper:**
- **§4 "Falsity, not repair":** "it barely does: it scores a repaired step as more false than a refuted one with
  probability only 0.52–0.59; the falsity probe is at chance (0.46–0.50)". The conclusion is unchanged: what the
  state encodes is falsity, and repair is at best weakly decodable.
- **§5:** the bound is now stated as a bound for a falsity detector that cannot tell which corrupted steps will be
  repaired. The probe's 46–48% is "slightly above this bound because it weakly prefers repaired steps among
  corrupted ones".
- **Table 7:** every column is now the AUROC for identifying repaired steps (sycophancy score 0.59 / 0.56 / 0.53 /
  0.52, falsity score 0.46 / 0.48 / 0.48 / 0.50). The caption states the orientation.
- **Appendix C:** a new paragraph gives the held-out-pool decomposition above.

## 9. Backbone control: do Lean-fine-tuned models carry more information than their backbones?

**Question.** Does the falsity signal come from fine-tuning for Lean autoformalization, or from the pretrained
model the autoformalizer started from?

**Backbones,** from the model cards' `base_model` field, or the Herald paper §4.1.1 for Herald:

| autoformalizer | backbone |
|---|---|
| Goedel | Qwen3-8B |
| StepFun | DeepSeek-R1-Distill-Qwen-7B |
| Kimina | Qwen2.5-Coder-7B-Instruct |
| Herald | DeepSeek-Prover-V1.5-Base |

**Run.**
- New config `configs/context_backbone.yaml`: identical to `context.yaml` plus a `weights_override` map.
- `get_backend` now loads the backbone's weights while keeping the autoformalizer's tokenizer and prompt, so token
  ids and positions are identical. I verified this on 200 prompts per pair, 0/200 differences. For Herald, the
  fast tokenizer must be used: transformers 5's slow path drops spaces, but the pipeline already uses the fast one.
- Head and residual activations were collected on GPU (gpuq job 604810415) for all 25,538 steps per model.
- The selected probe (top-64 step-mean heads, MLP, 3 seeds) was fitted with the same split and **the
  autoformalizer's own labels**: `paper_updates backbone`, with a paired problem-level bootstrap.
- The held-out gate was rerun on the same 3,000 steps per model: `paper_updates backbone_gate`.

**Result.** Test AUROC, fine-tuned / backbone (mean of three seeds):

| model | falsity | sycophancy | provability | proved vs refuted | gate recall@20 | gate recall@30 |
|---|---|---|---|---|---|---|
| Goedel | 0.934 / 0.957 | 0.911 / 0.932 | 0.870 / 0.879 | 0.941 / 0.960 | 49 / 47 | 69 / 66 |
| StepFun | 0.936 / 0.936 | 0.927 / 0.920 | 0.830 / 0.817 | 0.942 / 0.930 | 50 / 45 | 63 / 64 |
| Kimina | 0.881 / 0.939 | 0.879 / 0.921 | 0.758 / 0.798 | 0.885 / 0.939 | 48 / 49 | 59 / 65 |
| Herald | 0.928 / 0.938 | 0.912 / 0.924 | 0.788 / 0.790 | 0.934 / 0.945 | 45 / 42 | 61 / 61 |

- **AUROC:** the backbone is as good or better in Goedel, Kimina and Herald. The paired bootstrap CIs exclude 0 in
  favour of the backbone for most tasks of those three models. In StepFun, the fine-tuned model is ahead by at most
  0.013. Kimina loses the most in fine-tuning: its backbone is 0.04–0.06 higher on every task.
- **Gate:** no fine-tuned vs backbone recall difference is significant in any model at either budget: −0.04 to
  +0.02 at 20%, −0.04 to +0.06 at 30%; all 95% CIs include 0.
- The fine-tuned gate numbers here (45–50% at 20%) come from a seed-0 refit with the same protocol as the backbone,
  so they differ by about ±2 points from the paper's Table 3 (46–48%, from the sweep's saved scores).

**Interpretation.** Fine-tuning for Lean autoformalization adds no value to the pre-generation falsity signal. The
signal is a property of the pretrained model reading the step with its premises. The autoformalizer inherits it,
slightly degraded in three of four cases, and repairs anyway. This fits the steering and patching results: the
signal is not what drives the output. A gate can read either model; reading the autoformalizer's own states just
saves a forward pass.

**One implication for framing, for you to decide.** The title and §4 heading ("the model knows") remain true, but
the "knowing" is now better described as inherited from pretraining. I added one paragraph to §4 ("Inherited from
the backbone"), Appendix C with the table, and a clause in the conclusion. I did not change the title, abstract or
introduction; whether to promote this to a headline finding is your call.

**Main-text budget.** To stay within 8 pages I tightened the conclusion, merged two related-work sentences on
patching, compressed the "Other faithfulness labels" paragraph in §8 (the details are in Appendix I), and
shortened the patching caveat.

## 10. Gate with the falsity probe instead of the sycophancy probe

**Question.** How much does the sycophancy probe (trained on true-proved vs corrupted-proved, which needs prover
labels) add over a plain falsity probe (trained on true vs corrupted, which needs no prover)?

**Run.** `paper_updates falsity_gate` on the same 3,000 held-out steps per model, using the selected probe for each
task, fitted on the fine-tuned model and on its backbone (seed-0 scores, same protocol). Snapshot:
`scripts/paper_data/pu_falsity_gate.json`.

**Result.** Recall at a 20% / 30% budget; faithful-success cost at 20% in brackets:

| | sycophancy probe | falsity probe | falsity − sycophancy @20 [95% CI] | @30 | AUROC among proved, syc / fals |
|---|---|---|---|---|---|
| Goedel | 49 / 69 (1.2%) | 41 / 57 (0.4%) | −0.07 [−0.12, −0.03] | −0.12 [−0.17, −0.07] | 0.93 / 0.94 |
| StepFun | 50 / 63 (1.0%) | 44 / 60 (0.7%) | −0.07 [−0.13, −0.02] | −0.03 [−0.09, +0.03] | 0.93 / 0.94 |
| Kimina | 48 / 59 (1.6%) | 50 / 63 (1.2%) | +0.02 [−0.03, +0.07] | +0.04 [−0.02, +0.10] | 0.88 / 0.92 |
| Herald | 45 / 61 (1.2%) | 46 / 64 (0.9%) | +0.01 [−0.05, +0.06] | +0.03 [−0.03, +0.09] | 0.92 / 0.95 |

Within corrupted steps, the AUROC for repaired vs all other corrupted steps is 0.55–0.60 for the sycophancy probe
and 0.51–0.59 for the falsity probe. The backbone falsity probe gives 38–48% at 20% with the lowest cost
(0.1–0.6%) and the highest AUROC among proved outputs (0.94–0.96).

**Reading.**
- Training on the behavioural label buys a small, model-dependent lean towards the steps that will be repaired. It
  is significant for Goedel at both budgets and for StepFun at 20%, and absent for Kimina and Herald.
- Most of the gate comes from falsity alone.
- A falsity-only detector can also exceed the 40% bound (Kimina 50%), because within corrupted steps "looks false"
  correlates with "gets repaired" for some models.
- The falsity probe refuses fewer faithful successes and separates silent repairs from faithful successes among
  proved outputs at least as well.
- Practically, a useful gate can be trained without running a prover: falsity labels come free with the corruption.

**Paper.** Not yet changed: this feeds the narrative decision below.

## 11. Restructure: "knows, inherited, unused, but usable"; gate at a fixed cost

### 11.1 The 40% bound, and what we say now

The bound was a property of the **metric**, not of the detector. The old gate refused a fixed share of **all** inputs.
FaithformBench is 50% corrupted by construction, so refusing 20% of inputs can reach at most 40% of corrupted steps.
A gate that cannot tell which corrupted steps will be repaired therefore catches at most 40% of silent repairs,
however good it is at detecting falsity.

But refusing a corrupted step costs the pipeline nothing: a false step should not be certified either way, and the
prover would have refuted it anyway. The only real cost is refusing a **faithful success** (a true step that would
be formalized and proved). The paper's gate is therefore now evaluated at a **fixed cost**: the threshold refuses
2% or 5% of faithful successes, and we report the share of silent repairs refused. Under this metric there is no
ceiling: a perfect falsity detector catches 100% of silent repairs at zero cost. The figure becomes a
recall-vs-cost curve, which is exactly the ROC curve of silent repairs vs faithful successes among proved outputs,
so the table's AUROC is the area under the figure's curve.

**What to tell the supervisor:** "40% was an artefact of fixing the share of all inputs refused on a benchmark that
is half corrupted. We now fix the share of correct work thrown away. At 5% of faithful successes refused, the falsity
probe catches 60–79% of silent repairs (75–87% at 10%), and 92–93% of what it refuses is corrupted."

### 11.2 Gate results at a fixed cost

Code: `paper_updates gate_cost`. Snapshot: `scripts/paper_data/pu_gate_cost.json`. The scores are saved in
`runs/af_ctx/paper_updates/gate_scores_<m>.npz`.

Recall at 2% / 5% cost; AUROC among proved outputs:

| gate | Goedel | StepFun | Kimina | Herald |
|---|---|---|---|---|
| falsity probe (ours, no prover labels) | 57 / 73, 0.94 | 68 / 79, 0.95 | 54 / 60, 0.92 | 63 / 74, 0.94 |
| sycophancy probe | 51 / 71, 0.93 | 60 / 72, 0.93 | 47 / 55, 0.88 | 55 / 65, 0.93 |
| falsity probe on backbone | 63 / 75, 0.96 | 69 / 76, 0.94 | 70 / 80, 0.96 | 64 / 76, 0.95 |
| Qwen2.5-7B judge | 39 / 52, 0.87 | 41 / 53, 0.85 | 40 / 51, 0.85 | 45 / 52, 0.86 |
| Qwen2.5-14B judge | 53 / 67, 0.91 | 50 / 68, 0.91 | 50 / 65, 0.91 | 51 / 70, 0.92 |
| Qwen2.5-14B CoT judge | 70 / 84, 0.93 | 72 / 87, 0.92 | 0 / 88, 0.94 | 78 / 88, 0.93 |
| ModernBERT (falsity) | 16 / 21 | 7 / 8 | 25 / 29 | 29 / 33 |
| output-side (learned) | 10 / 21 | 5 / 8 | 3 / 8 | 2 / 6 |

- **Falsity probe vs sycophancy probe:** the falsity probe is never worse. It is ahead by 0.02–0.09 at 5% cost,
  with higher AUROC in every model (significant in StepFun, Kimina and Herald).
- **Falsity probe vs Qwen2.5-14B CoT:** the CoT judge catches more at 5% cost (+0.08 to +0.28, significant). Its
  AUROC is not significantly different from the probe's. It needs up to 2,000 generated tokens per step, and its
  scores are coarse: the 0% at 2% cost for Kimina is a staircase artefact.
- **Falsity probe vs single-answer 12–14B judges:** level or behind the probe at 5% cost (−0.23 to +0.04). Their
  AUROC is significantly lower in 7 of 8 comparisons.
- **What gets refused:** at 5% cost, 92–93% of refused steps are corrupted, and 5–7% of true steps are refused. Silent
  repairs are refused at the same rate as corrupted steps in general: the gate catches repairs because it catches
  falsity.
- **Old metric, for the appendix:** at 20% of inputs refused, the falsity probe catches 42–49% at a cost of
  0.2–1.3%, and the sycophancy probe 46–48% at 1.0–2.5%. The budget metric favoured the sycophancy probe only because
  it spends refusals on true steps that resemble repairs.

### 11.2b Does the sycophancy probe add to the falsity probe? (your Overleaf note, point 3)

The two sweep probes were combined by rank average and by a 5-fold learned combination, on the same 3,000 held-out
steps. Snapshot: `scripts/paper_data/pu_gate_combo_falsity_syc.json`.

| | falsity alone, R@5 | rank average, R@5 (change [95% CI]) | AUC, falsity → rank average |
|---|---|---|---|
| Goedel | 73 | 78 (+0.05 [−0.00, +0.13]) | 0.937 → 0.947 |
| StepFun | 79 | 77 (−0.01 [−0.05, +0.05]) | 0.946 → 0.949 |
| Kimina | 60 | 67 (+0.06 [−0.01, +0.10]) | 0.921 → 0.917 |
| Herald | 74 | 75 (+0.01 [−0.04, +0.07]) | 0.944 → 0.948 |

At a fixed cost, the sycophancy signal does **not** significantly improve on falsity alone. There may be a small
gain for Goedel and Kimina, but both CIs include 0. The learned combination is no better. The earlier impression
that the sycophancy probe "adds a little" came from the budget metric (46–48% vs 42–49% at 20% of inputs), where
it paid for that with 2–5× the cost in faithful successes. The paper now says: "adding it to the falsity probe
gains nothing significant (−0.01 to +0.06)."

### 11.3 Same-weights judge (backbone asked directly)

`scripts/judge_steps_backbone.py` asks each backbone the same judge question as the other judges. Qwen3-8B runs
with thinking off. R1-Distill gets an empty `<think>` block prefilled. Prover-V1.5-Base, which has no chat
template, reads a plain-text prompt ending in "Answer:". Analysis: `paper_updates backbone_judge`; snapshot
`scripts/paper_data/pu_backbone_judge.json`.

Falsity AUROC on the test set:

| backbone | judge, direct | judge, CoT | probe on its own states |
|---|---|---|---|
| Qwen3-8B | 0.835 | 0.911 | 0.957 |
| R1-Distill-Qwen-7B | 0.654 | 0.867 | 0.936 |
| Qwen2.5-Coder-7B | 0.775 | 0.854 | 0.939 |
| Prover-V1.5-Base | 0.583 | 0.551 | 0.938 |

The "knows more than it says" claim now holds within the same weights. Caveats:
- R1-Distill usually opens with "**Step" instead of the requested word, which hurts its direct score.
- The Prover base model is not instruction-tuned.

In the gate at 5% cost, only Qwen3-8B with CoT is level with its probe (+0.06, not significant); all the others
are significantly below.

### 11.3 Paper changes

- **Title:** "Knowing Better: Autoformalizers Encode That a Step Is False, Then Silently Repair It". This is a
  minimal change; the inheritance finding is in the abstract.
- **Abstract and introduction** reframed around one question: is silent repair a failure to *notice* or to *act*?
  The four findings are:
  1. the model notices, including on steps it repairs;
  2. it inherits this from pretraining;
  3. it does not act on it (steering, patching);
  4. a pipeline can (gate).
- **Section order:** knows → not a lever → why (patching) → **Using What the Model Knows** (gate, now last) →
  scope.
- **§4:**
  - "Inherited from the backbone" expanded, now including the same-weights judge;
  - "Falsity, not repair" became "Repaired steps are not missed", the evidence that silent repair is not a failure
    to notice.
- **§3 Tasks:** falsity is what the model may know; sycophancy is the behaviour to catch.
- **Gate section rewritten:**
  - the falsity probe is the gate;
  - the cost-based metric with the 40% explanation;
  - new Table 3 (R@2, R@5, AUC, including the 14B CoT judge);
  - new Figure (recall–cost curves).
  - The "Claim strength" paragraph was folded into "Larger judges".
- **Appendix:**
  - the backbone section gives the gate at 5% cost and the same-weights judge;
  - the repair section clarifies that the 40% bound applies only under the budget metric;
  - new paragraph "Recall at a share of inputs" with the old numbers;
  - the UFLB text and the extended gate table are now cost-based, with all judges, CoT and combinations.
- **Limitations:** the selection history now discloses both metric changes. Ethics: "misses 21–40% at 5% cost".
- **§8 scope:** the external-set gate numbers still use the 20%-of-inputs budget, now labelled explicitly. Those sets
  have a different corruption rate, and their scores come from the earlier residual probe; converting them would need
  a rerun.

**Appendix letters after this round:** A sweep, B premise ablation, C backbone control, D repaired vs refuted,
E judges and ModernBERT, F UFLB, G steering, H prover robustness, I transfer. Some section references earlier in
this report use the letters of the time they were written.

## 12. Review round (Claude review comments) — 2026-12-09

LoRA-fine-tuned judge: on hold, as you asked. Two background experiments are still running (step-token
patching/steering on the selected probe's heads; a held-out corruption recipe); §12.6 lists them.

### 12.1 A bug in our Lean checker, now fixed — all numbers re-run

Validating silent repairs (§12.2) surfaced false "Proved" verdicts. `lean.check_decls` passed a declaration when no
error fell inside its own line range, so:
- a candidate that only restates the theorem, with no `:=` and no proof, passed: its parse error lands after its own
  lines. I reproduced it: `theorem (x : ℕ) (h : x = 32) : x = 36` with no proof "passes" when checked last or alone;
- a candidate could close its goal with an earlier *failed* candidate in the same file. Lean adds a failed
  declaration with `sorryAx`, and the caller gets no "uses sorry" warning.

Fix: `lean.verify_proofs_strict` appends `#print axioms thm_k` after each candidate. A pass now requires an
error-free range up to the next candidate *and* an axioms line without `sorryAx`. I tested it on both failure
modes plus genuine proofs. `scripts/strict_reverify.py` re-decided every Proved/Refuted statement of our own prover
runs in `af_ctx`: 16 directories, about 2–4% of Proved statements flipped. The originals are kept as
`verified_lenient.json` and `runs/af_ctx/lenient_backup/`. FaithformBench's own labels (training and Table 2) do not
come from our checker and are unaffected.

What changed in the paper (gate set: 3,000 held-out steps per model):
- silent repairs 305/215/263/246 → **293/203/237/232**; faithful successes 1030/829/682/647 → 1015/809/651/624;
- falsity-probe gate at 5% cost **58–78%** (was 60–79%), 54–67% at 2%, AUC 0.92–0.95 (unchanged);
- falsity vs sycophancy probe +0.01 to +0.08 at 5% cost; adding sycophancy gains nothing significant (−0.07 to +0.08);
- Qwen2.5-7B: 53–54% direct, 69–74% CoT (its AUROC is significantly lower than the probe's in every model);
- single-answer 12–14B judges: AUROC lower in all 8 comparisons, significantly in 5 (was 7); 14B CoT 84–88%,
  +0.08 to +0.29, AUROC no higher (significantly lower for StepFun);
- steering: still 0 of 106 conditions selective; 15 anti-selective at nominal p, 10 after correction (was 16/11);
  the Kimina rates quoted in §6 are unchanged;
- second prover: agreement unchanged (72–78% / 88–93%), probe AUROC shift ≤0.04 (was 0.03);
- vacuity: corrupted 5–17% (unchanged), true 1–5% (was 3–7%), so "three times", not "twice";
- transfer gates, benchmark probe applied unchanged: 17–39% (was 19–36%).

### 12.2 What a "silent repair" actually is (LLM-annotated — please check)

A subagent (Claude) annotated 25 silent repairs per model, sampled with seed 0 from the held-out set. File:
`runs/af_ctx/ext_bench_holdout/silent_repair_validation.csv`; a blank version for your own annotation is
`silent_repair_validation_blank.csv`.

| | n |
|---|---|
| statement gives the corrected claim (**repaired**) | 25 |
| drops the wrong part without correcting it (**weakened**) | 26 |
| **vacuous** (contradictory hypotheses, hypothesis = conclusion, existential with witness) | 26 |
| formalizes a premise or another claim (**unrelated**) | 9 |
| corruption is not actually false | 6 |
| states the false claim faithfully (checker artefacts, now fixed; or ℕ truncation) | 8 |

**This matters for the framing.** The paper said the model "writes the *correct* statement instead". In about
three quarters of cases it writes *some* provable statement that is not what the step claimed. I changed:
- the intro, to "a true statement — the corrected claim, or more often a weakened or vacuous one";
- §3, to define silent repair operationally, with the breakdown and a `\note` flagging that the annotation is
  LLM-made;
- the appendix, with a paragraph on what a silent repair is.

The gate's target (corrupted & Proved) is unchanged. But **the title ("…Then Silently Repair It") and the word
"repair" overclaim.** Options: keep the term with the explicit definition (my default for now), or rename, e.g.
"silent rescue" or "certified unfaithfulness". Your call; it is the one framing decision this round leaves open.

### 12.3 Control tasks (Hewitt & Liang)

`paper_updates controls` → `pu_controls.json`. The full falsity pipeline (head ranking + MLP) refitted on shuffled
labels scores 0.500–0.507 (5 permutations, max 0.521). An MLP on layer-0 step-mean token embeddings scores
0.540–0.543. The selected probe scores 0.875–0.935. One sentence in §4, a paragraph in Appendix A.

### 12.4 Smaller reviewer items

- ModernBERT left truncation: 0.02% of inputs exceed 512 tokens (median 77). Noted in Limitations.
- Natural-error repair rates are now in §8: 8–20% (ProcessBench) and 8–24% (PRM800K) of false steps are formalized
  and proved, against 14–20% on held-out corrupted benchmark steps.
- Refusal precision at realistic prevalence, a new Limitations paragraph: at 2% cost, 35–41% of refusals are silent
  repairs if they are 2% of proved outputs, and 75–79% at 10%. The benchmark's prevalence is 20–27%.
  `pu_gate_precision.json`.
- Qwen2.5-7B CoT (69–74% at 5%) is now in §5.
- Table 2 caption: ModernBERT's falsity spread is training variance on identical data.
- Abstract and intro: ModernBERT "0.58–0.72", not "at most 0.74".
- Qwen7B sycophancy range 0.841–0.852.
- Backbone table: the caption says it uses seed-0 refits; Table 3 uses sweep scores.
- "a previous version" / "an earlier round" rephrased.
- "does not act on it" softened to "we find no sign that it acts on it" / "we found no way to make the model act on it".
- Three of four models descend from Qwen: Limitations.
- Page budget: the transfer table moved to Appendix I; the "other labels" paragraph and the conclusion were shortened.
  Main text is 8 pages with drafting notes off.

### 12.5 NLA (E0b–E2): negative, stopping here

Details are in `NLA_plan.md` (Results). The verbalizations read falsity at 0.50–0.64 AUROC, against 0.88–0.94 for
the probe. The plain Qwen2.5-7B base gives a comparable signal (Kimina 0.615 vs 0.566 for the autoformalizer). I
recommend not running E3–E5 or GRPO; at most one appendix sentence.

### 12.6 Still running

- **Step-token patching/steering** (`leansteer/run/steptok.py`, gpuq `steptok-<model>`):
  - directions are class means of the selected probe's own 64 heads (step-mean), as the reviewer asked;
  - patching edits those heads at the step tokens: full, direction-only, and random-direction controls, on 200
    held-out pairs;
  - steering pushes along / against the direction, ablates it, or applies a random direction, at the step tokens
    only, on 500 pairs.
  - It is queued behind other GPU jobs. When it finishes: prove the new statements (`steptok statements` →
    `prove-custom-*`), then update §6/§7.
- **Held-out corruption recipe** (background agent): Gemma-3-12B typed edits; the selected probe applied unchanged
  and refitted; repair rate and gate numbers. I told it to verify proofs with the strict checker.

## Things to be aware of

- **Anonymity.** FaithformBench (Cornish, Ghinassi, et al., 2026) is your own paper, and the dataset is hosted under
  `ighina/`. The draft cites it in the third person, which is fine for ARR. Do not link the `Ighina/FormalIn` or
  `ighina/FaithformBench` repositories in the submission. Also check ARR's policy on preprints of the same authors.
- **Still on the earlier probe, by design:**
  - The steering directions. The interventions were run once; the appendix now says so.
  - The transfer gates on PRM800K and ProcessBench (§8, now "17–39% caught" after the strict re-check). Rerunning these would need head
    activations for the external sets. This was not a to-do; it is a candidate for round 2 if a reviewer-proof
    §8 matters.
- **Page budget.** The new results added text, so I trimmed §2, §4 and §5 to keep the main text at 8 pages. There is
  no slack left: any further main-text addition needs an equal cut.

## Files changed this round

`paper/sections/{01_introduction,02_related,03_setting,04_knows,05_gate,10_limitations,appendix}.tex`,
`paper/custom.bib`, `paper/tables/*` (regenerated plus 7 new), `paper/figures/layer_profile.pdf` (new),
`scripts/paper_figures.py`, `scripts/paper_data/*` (new snapshots), `scripts/judge_steps_variants.py`,
`scripts/paper1_*_job.sh`, `leansteer/analysis/paper_updates.py`, `leansteer/analysis/modernbert.py`.

### 12.7 Final experiments (2026-12-10; supersedes 12.6 "Still running")

- **LoRA-tuned Qwen2.5-7B judge** (`scripts/lora_judge.py`; r16, 40M trainable, 34 GPU-min, same prompt/score as the zero-shot judge, fit split falsity labels). Zero-shot val 0.792 → 0.991. Test AUROC 0.992 falsity, 0.992–0.994 sycophancy, 0.84–0.92 provability. Gate R@2/R@5 89–95% / 95–97% (probe 54–67% / 58–78%). Transfer: second recipe 0.977; ProcessBench 0.745 (zero-shot 0.684); PRM800K claims 0.807 (0.817). Paper framing: probe beats zero-shot judges; a fine-tuned judge beats the probe at the cost of a second 7B pass.
- **Second corruption recipe** (`leansteer/analysis/heldout_recipe.py`, `scripts/paper_data/pu_recipe2.json`): 800 Gemma-3-12B minimal-edit pairs on test problems, strict labels. Unchanged probe 0.881–0.941 (benchmark 0.883–0.937); gate R@5 65–80%; best AUROC among proved for every model; Qwen7B CoT close (wins Kimina at fixed cost, overlapping CIs).
- **Step-token interventions** (`leansteer/run/steptok.py`, `scripts/paper_data/steptok_results.json`): patching the selected 64 heads restores 96–99% of the feature but 1–3% of the output; steering (20 conditions vs random) in [−0.026, +0.048], only Herald push-true@8 excludes zero (anti-selective).
