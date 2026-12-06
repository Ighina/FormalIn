# Splitting the repository: FormalIn and FormalIn2

Draft plan, 2026-12-06. Nothing has been moved yet.

Two papers come out of this repository (`github.com/Ighina/FormalIn`):

- **FormalIn**: silent repair of false steps; probes on autoformalizer states read before generation
  (FaithformBench-AF, gate, steering, patching). Paper draft on branch `paper-acl`.
- **FormalIn2**: controlled Lean-side perturbations of trusted pairs; probes for unfaithful formalization
  (miniF2F, Lean-Workbook). Lives in `new_plan/`. Follow-up proposal FormOSA.

Goal: two repositories that each run on their own, keep their history, and do not copy code silently.

---

## 1. What belongs where

| path | FormalIn | FormalIn2 | note |
|---|---|---|---|
| `leansteer/` (package) | yes | partly, see section 2 | the FormalIn code base |
| `leansteer/analysis/{equiv,vacuity,verif}.py`, `leansteer/run/verif.py` | yes | copy of `equiv.py` | December faithfulness-label work; reported on the LeanSteer page; FormalIn2's real-world note uses the equivalence check |
| `configs/` | yes | `context.yaml` only as a dependency (see section 2) | |
| `scripts/` launchers, `build_formalin.py`, `formalin_template.html`, `judge_steps.py`, `judge_prm800k.py` | yes | no | |
| `scripts/judge_formalization.py` | yes (ProofNetVerif judges) | yes (FormalIn2 judges) | shared; copy into FormalIn2 |
| `tests/` | yes | no | `new_plan/tests/` goes with FormalIn2 |
| `README.md`, `background.md`, `context_comparison.md`, `iter2.md`, `tracer_plan.md`, `qualitative_examples.md` | yes | no | |
| `HANDOFF_SILENT_REPAIRING_INTERNAL_PROBES.md` | yes | no | |
| `new_plan/` (package `flp`, configs, docs, results, scripts, tests) | no | yes, becomes the repository root | |
| `new_lean_perturbation_version.md` | no | yes | the FormalIn2 specification |
| `ambitious_plan_main_goal_and_assessment.md`, `pages/formosa.html` | no | yes | FormOSA, a FormalIn2 follow-up |
| `github_repo_division.md` (this file) | yes | no | |
| branch `paper-acl` | yes | no | |

## 2. Shared code: the one real decision

`new_plan/flp` imports six things from `leansteer`:

| import | used for |
|---|---|
| `leansteer.run.collect.get_backend` (with `leansteer.models.backend`, `leansteer.models.registry`) | loading the autoformalizers and capturing activations |
| `leansteer.experiment.load_config` + `configs/context.yaml` | model settings for the backend |
| `leansteer.config` | scratch paths (prover run directory) |
| `leansteer.run.prove.{extract_candidate, read_candidates}` + `prove-custom-gen` CLI stage | DeepSeek-Prover search |
| `leansteer.analysis.sweep.fit_mlp` | MLP probes |
| `leansteer.analysis.modernbert.train_eval` | ModernBERT baseline |

Options:

- **A. Vendor a small core into FormalIn2 (recommended).** Copy `models/backend.py`, `models/registry.py`, the
  `get_backend` function, `fit_mlp`, `train_eval`, the prover runner (`run/prove.py` generation part and its two
  helpers) and a minimal config into `flp/core/`, with a header naming the source commit. About 1,500 lines. Each
  repository is then self-contained; the cost is two copies of the backend to maintain, which is acceptable because
  the backend is stable and the papers will freeze their code.
- B. Publish `leansteer` as an installable package and depend on a pinned version. Cleaner in principle, but it
  ties FormalIn2 releases to FormalIn and needs packaging work now.
- C. Git submodule. Least work today, most friction for anyone cloning; not recommended for paper code.

## 3. Steps (option A)

1. **Freeze.** Wait until the FormalIn paper thread (worktree `.claude/worktrees/acl-paper`, branch `paper-acl`)
   reaches a stable point; do not rewrite history it depends on.
2. **Create the FormalIn2 repository with history**: clone, then
   `git filter-repo --path new_plan/ --path new_lean_perturbation_version.md --path ambitious_plan_main_goal_and_assessment.md --path pages/formosa.html --path scripts/judge_formalization.py --path-rename new_plan/:`
   on the `FormalIn2` branch. This keeps the commit history of those files only. Push to a new GitHub repository
   (name to decide, e.g. `Ighina/FormalIn2`).
3. **Vendor the core** (section 2, option A) in one commit, with the source commit hash in each file header;
   replace `from leansteer...` imports with `from flp.core...`; move `PYTHONPATH=.:..` out of every script.
4. **Make it run alone**: own `pyproject.toml` (package `flp`), own `README.md` (from `new_plan/README.md`), the
   prover stage as an `flp` CLI stage instead of `leansteer.cli prove-custom-gen`, paths in `configs/pilot.yaml`
   unchanged (`/scratch/users/iacopog/leansteer/new_plan/...`). Run the test suite (44 tests) and one end-to-end
   smoke run on 20 problems.
5. **Clean FormalIn**: on `main`, remove `new_plan/` and the FormalIn2 files in one commit whose message points
   to the new repository; keep `scripts/judge_formalization.py` (ProofNetVerif uses it). Rename the GitHub
   repository only if wanted; `Ighina/FormalIn` can stay as is.
6. **Artifacts**: no change needed (they are hosted pages); update the repository links in FormalIn2-Logs,
   FormOSA and the handoff document.
7. **Data**: run outputs stay on scratch for both; nothing large is in git (the repository is 8 MB).

## 4. Before starting

- Decide the new repository's name and visibility.
- Decide whether the December faithfulness-label work (ProofNetVerif, vacuity, equivalence check) is cited in
  the FormalIn paper; if not, it could move to FormalIn2 instead.
- Make sure the `FormalIn2` branch is pushed and up to date (it is, as of this commit).
