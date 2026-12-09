# new_plan - taxonomy-driven Lean perturbations and faithfulness probes

**Purpose (updated 2026-12-09):** a lightweight faithfulness checker for natural-language–Lean pairs. It is
extensible to any kind of error that can be reproduced by perturbing a correct Lean statement, and it runs over
whole collections to flag unfaithful pairs by category. Next: a pilot flagging study checked by Claude and humans,
then a longitudinal study of prevalence in collections of mathematics with Lean code. See
`docs/PURPOSE_AND_STUDIES.md`.


Implements `../new_lean_perturbation_version.md`. Self-contained package `flp`; reuses the model backend, the
Lean build and the prover runner of `../leansteer` (see `docs/REPOSITORY_AUDIT.md`).

```
configs/   pilot.yaml (everything an experiment needs), model.yaml, datasets.yaml, environment.yaml (audit facts)
flp/       taxonomy.py        seven categories; T1-T4 implemented, T5-T7 registered as not_implemented
           lean_syntax.py     lossless token tree for Lean statements
           perturb/           numerical (T1), relational (T2), logical (T3), assumptions (T4), controls (EQ), pending (T5-T7)
           lean.py            running Lean; acceptance by positive evidence
           validation.py      certificates: truth_value, both_true, interderivable, component
           datasets.py        miniF2F and Lean-Workbook loaders, sampling, problem-level split, notation port
           build.py           prepare → generate → elaborate → certify-cheap → prover-export/import → finalize
           activations.py     retrospective-pair prompt, final input token, all layers, cached
           probes.py          A (per category), B (joint), C (cross-taxonomy, controls), D (datasets), E (text controls)
           report.py          tables, plots, docs/EXPERIMENTS.md
scripts/   run_cpu_stages.sh, run_gpu_stages.sh, and one wrapper per stage
tests/     40 tests (syntax, every generator, registry, loaders, split, certificates through Lean)
docs/      REPOSITORY_AUDIT.md, TAXONOMY.md, VALIDATION_PROTOCOL.md, EXPERIMENTS.md (generated)
results/   small result files copied from the data root (tables, plots, selected.json)
```

Large artefacts (activations, certificates, prover output) live under
`/scratch/users/iacopog/leansteer/new_plan/<run>/`.

## Run

```bash
cd new_plan && export PYTHONPATH=.:..
python -m pytest -q tests
systemd-run --user --unit=flp-cpu --working-directory=$PWD bash scripts/run_cpu_stages.sh   # Lean, CPU
gpuq submit -g 1 --name flp-pilot --detach -- bash scripts/run_gpu_stages.sh                 # prover, activations, probes
python -m flp.cli report --config configs/pilot.yaml
```

Every stage is `python -m flp.cli <stage> --config configs/pilot.yaml` and can be re-run on its own.

## Label convention

`label` 1 = faithful, 0 = unfaithful, empty = not in the primary dataset. `semantic_validation` and `group` are
separate fields; see `docs/VALIDATION_PROTOCOL.md` for what each group means and why validity-preserving
perturbations are not negatives.
