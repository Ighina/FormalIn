# FormalIn paper (ACL Rolling Review draft)

Working title: *Knowing Better: Autoformalizers Encode That a Step Is False Before They Silently Repair It*.
Target: ACL 2027 via ARR, long paper. The ARR submission deadline for ACL 2027 is **4 January 2027 (AoE)**;
check https://2027.aclweb.org before submitting.

## Overleaf

This folder is an Overleaf project as is: upload `formalin_acl_overleaf.zip` (New Project -> Upload Project), or
upload the folder contents. Main document `main.tex`, compiler pdfLaTeX, TeX Live 2025 or later.
Style files `acl.sty` and `acl_natbib.bst` are the official ones from github.com/acl-org/acl-style-files (June 2026).

```
main.tex               preamble from the ACL template ([review] = anonymous), \input of every section
sections/              00_abstract ... 10_limitations, appendix
tables/                probe_results, gate_results, label_distribution (generated; do not hand-edit)
figures/               gate_curves, sweep_landscape, patching (generated PDFs)
custom.bib             bibliography; entries marked "% VERIFY" need checking against the papers
```

Draft notes render in red (`\todo{}`) and blue (`\note{}`). Set `\draftfalse` in `main.tex` to hide them.
For camera-ready, remove `review` from `\usepackage[review]{acl}`.

## Regenerating tables and figures

From the repository root:

```
NUMPY_MADVISE_HUGEPAGE=0 python scripts/paper_figures.py
```

It reads the frozen snapshots in `scripts/paper_data/`:
`formalin_data.json`, the FormalIn page data (built 2026-11-26 by `scripts/build_formalin.py`), and
`patch_results.json`, a copy of `runs/af_ctx/patch_results.json`.

## Where each number comes from

| paper location | numbers | source |
|---|---|---|
| Table 1 (labels), Table 2 (probe), Table 3 + Fig. 2 (gate), Fig. 1 (sweep) | all | `scripts/paper_data/formalin_data.json` (iteration-2 probe; post split-leak fix) |
| Fig. 3, §7 | patching fractions | `scripts/paper_data/patch_results.json`, `runs/af_ctx/report/patch.md` |
| §4 premise ablation, App. B | bare vs ctx | `context_comparison.md`, `runs/af_ctx/report/summary.md` (residual, last prompt token) |
| §4 falsity-not-repair | 0.37-0.45, 0.60-0.67 | LeanSteer Evidence Map, README §1 (residual, last prompt token) |
| §5 output gate, larger judges, combos; App. C | | `runs/af_ctx/report/holdout_sycophancy.md` (earlier residual/head probes) |
| §6, App. E | 106 conditions, q = 0.27, 16/11 anti-selective, TC 0.07 -> 0.57 | `runs/af_ctx/report/selectivity.md`, README §3 |
| §8, App. G | transfer | `runs/af_ctx/report/summary.md`, `verif.md`, `tracer_audit.md`, Evidence Map |
| App. D | UFLB | `runs/af_ctx/report/holdout_gates.md` (750 pairs) |
| App. F | prover relabel | `runs/af_ctx/report/summary.md` |

**Discrepancy resolved in favour of the artefact.** The handoff and Evidence Map say "104 steering
conditions, smallest q = 0.19, 16 anti-selective". The current `selectivity.md` has 106 sycophancy conditions
(the Kimina multi-layer conditions were replaced by the 300-step replication), smallest q = 0.267, and 16
anti-selective at nominal p < 0.05 but 11 after BH correction. The paper uses the latter.

## Open items before submission (also marked in the PDF)

1. Rerun with the selected head probe (main-text configuration): the premise ablation, the repair-vs-refuted probe,
   the output-side gate, the 12-14B judges and the probe+judge combinations (these currently use the earlier
   residual/head probes; numbers are flagged in the text).
2. Robustness the handoff lists as cheap: ModernBERT with 3 seeds; 2-3 judge prompt wordings.
3. Appendix tables: selected heads per model; per-layer residual curves; steering summary table.
4. Check every `% VERIFY` bib entry (FaithformBench author list, Goedel-Prover-V2, Kimina, StepFun authors, Genadi et al. 2026).
5. Confirm the FaithformBench corruption model (the supplement's config says pre-generated DeepSeek perturbations).
6. Decide whether ProofNetVerif stays in §8 or is promoted to a main result.
7. ARR Responsible NLP checklist (filled in the submission form, not in the PDF).
