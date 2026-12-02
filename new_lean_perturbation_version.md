# Coding Agent Specification
## Taxonomy-Driven Perturbations for Probing Semantic Faithfulness in Lean Auto-Formalisation

**Project type:** Research implementation  
**Implementation strategy:** Pilot-first, modular, reproducible  
**Primary datasets:** miniF2F and Lean-Workbook  
**Taxonomy:** Seven categories (T1–T7)  
**Initial perturbation implementation:** T1–T4  
**Semantic validation:** Strict  
**Model:** Existing auto-formaliser and checkpoint  
**Primary experiments:** Taxonomy-specific probes and joint probe training

---

# 1. Project objective

Implement a controlled perturbation and probing framework to investigate whether the internal representations of an auto-formaliser encode the semantic faithfulness of natural-language-to-Lean translations.

The project starts from trusted natural-language/Lean statement pairs and generates controlled modifications of the Lean statements. These modifications should introduce semantic deviations while preserving Lean syntactic and type correctness.

The resulting dataset will contain:

- Original faithful NL–Lean pairs.
- Semantically unfaithful Lean perturbations.
- Semantically equivalent Lean transformations as negative controls.
- Metadata describing the perturbation category, subtype, level, and validation status.

The existing auto-formaliser will process the resulting pairs. Internal activations will be extracted and used to train probes.

The primary scientific comparison is between:

**Setting A — Taxonomy-specific probing**

Train separate probes for each perturbation category.

**Setting B — Joint probing**

Train one probe on the complete collection of perturbation categories.

The project should ultimately investigate whether a general signal of semantic faithfulness is accessible in the model's internal representations, or whether detectability is specific to individual types of mathematical errors.

# 2. Research questions

The implementation should support the following research questions.

**RQ1 — Taxonomy and perturbation**

Can characteristic types of semantic unfaithfulness in natural-language-to-Lean translation be reproduced through controlled Lean-side transformations?

**RQ2 — Internal representations**

Can probes distinguish faithful from unfaithful NL–Lean pairs using the auto-formaliser's internal activations?

**RQ3 — Taxonomy-specific versus joint training**

Do specialised probes outperform a general probe on their respective error categories? Does joint training produce a more general faithfulness detector?

**RQ4 — Generalisation**

Do probes generalise across perturbation categories, mathematical problems, and datasets?

# 3. Scope and implementation priorities

## 3.1 Full taxonomy

The implementation must support the following taxonomy.

| ID | Category | Example transformations |
|---|---|---|
| T1 | Numerical and symbolic errors | Constant, coefficient, exponent, index, sign, variable changes |
| T2 | Relational and operational errors | Equality, inequality, arithmetic operator, max/min changes |
| T3 | Logical structure errors | Quantifiers, implications, conjunctions, disjunctions, negations, scope |
| T4 | Hypothesis and assumption errors | Deletion, insertion, strengthening, weakening |
| T5 | Domain and type errors | Changes of mathematical domain, type, coercion |
| T6 | Structural and completeness errors | Missing clauses, incomplete conclusions, omitted conditions |
| T7 | Mathematical definition and semantic interpretation errors | Incorrect definitions, implicit existence assumptions, default-value semantics |

Each category must have:

- A unique identifier.
- A documented description.
- A list of transformation subtypes.
- A generator interface.
- Validation requirements.
- Unit tests.
- A metadata representation.

## 3.2 Pilot implementation

The initial pilot must fully implement T1–T4.

T5–T7 must be represented in the architecture but can initially return an explicit `not_implemented` status.

Do not silently substitute other transformations for unsupported categories.

## 3.3 Dataset scope

The final framework must support:

1. miniF2F.
2. Lean-Workbook.

For the initial pilot, use a manageable subset of both datasets, ideally including examples from different mathematical areas.

The subset must be deterministic and reproducible.

The implementation should support scaling to both complete datasets without requiring architectural changes.

## 3.4 Existing infrastructure

Before implementation, inspect the existing experimental repository.

Reuse the existing:

- Model checkpoint.
- Model loading code.
- Prompt templates.
- Dataset loaders.
- Activation extraction code.
- Probe training code.
- Evaluation infrastructure.

Do not introduce a different auto-formaliser or change the model checkpoint during the pilot.

Document any incompatibilities or required changes before modifying existing components.

# 4. Milestone 0 — Repository audit and baseline reproduction

**Objective:** Understand and document the existing infrastructure.

Tasks:

1. Inspect the repository structure.
2. Identify the exact model architecture and checkpoint.
3. Identify the existing miniF2F and Lean-Workbook dataset versions.
4. Identify the Lean and Mathlib versions.
5. Locate existing prompt templates.
6. Locate activation extraction and probe training implementations.
7. Determine available hardware and memory constraints.
8. Reproduce at least one existing baseline experiment, if the current repository supports it.

Produce:

- `docs/REPOSITORY_AUDIT.md`
- `configs/model.yaml`
- `configs/datasets.yaml`
- `configs/environment.yaml`
- A documented baseline execution command.

### Acceptance criteria

- The existing model loads successfully.
- Existing dataset loaders work.
- The baseline experiment can be executed or any blocking issue is documented.
- All relevant software versions are recorded.
- Existing experimental behaviour is preserved.

Do not proceed to full perturbation generation until the existing environment is understood.

# 5. Milestone 1 — Taxonomy and perturbation engine

**Objective:** Implement a modular system for generating controlled Lean-side perturbations.

## 5.1 Software architecture

Suggested structure:

```text
project/
│
├── configs/
│   ├── model.yaml
│   ├── datasets.yaml
│   ├── perturbations.yaml
│   ├── validation.yaml
│   └── experiments/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── perturbations/
│   └── splits/
│
├── src/
│   ├── taxonomy/
│   │   ├── registry.py
│   │   ├── definitions.py
│   │   └── metadata.py
│   │
│   ├── perturbations/
│   │   ├── base.py
│   │   ├── lean_ast.py
│   │   ├── numerical.py
│   │   ├── relational.py
│   │   ├── logical.py
│   │   ├── assumptions.py
│   │   ├── types.py
│   │   ├── structural.py
│   │   ├── semantic.py
│   │   └── dataset_builder.py
│   │
│   ├── validation/
│   │   ├── lean_parser.py
│   │   ├── elaborator.py
│   │   ├── equivalence.py
│   │   ├── counterexamples.py
│   │   └── validation_report.py
│   │
│   ├── datasets/
│   │   ├── minif2f.py
│   │   ├── lean_workbook.py
│   │   ├── harmonization.py
│   │   └── splitting.py
│   │
│   ├── activations/
│   │   ├── extraction.py
│   │   └── caching.py
│   │
│   ├── probes/
│   │   ├── models/
│   │   ├── training/
│   │   └── evaluation/
│   │
│   └── reporting/
│       ├── metrics.py
│       ├── plots.py
│       └── results.py
│
├── tests/
│   ├── test_taxonomy.py
│   ├── test_perturbations.py
│   ├── test_validation.py
│   ├── test_datasets.py
│   └── test_splits.py
│
├── scripts/
│   ├── prepare_datasets.py
│   ├── generate_perturbations.py
│   ├── validate_perturbations.py
│   ├── extract_activations.py
│   ├── train_probes.py
│   └── evaluate_probes.py
│
└── docs/
    ├── REPOSITORY_AUDIT.md
    ├── TAXONOMY.md
    ├── VALIDATION_PROTOCOL.md
    └── EXPERIMENTS.md
```

The agent may adapt this structure to the existing repository, but should preserve the conceptual separation between generation, validation, data handling, activation extraction, and probing.

## 5.2 Transformation requirements

All transformations must operate on the Lean statement, not on the natural-language statement.

Use Lean syntax trees or elaborated expression representations wherever possible.

Avoid unrestricted regex replacement.

Each transformation must:

1. Identify eligible expression nodes.
2. Select a node deterministically given a random seed.
3. Apply a controlled modification.
4. Produce a modified declaration.
5. Record the transformation.
6. Submit the candidate to validation.

The transformation engine must preserve the surrounding Lean environment and relevant declarations.

### T1 — Numerical and symbolic errors

Implement:

- Constant replacement.
- Coefficient replacement.
- Exponent replacement.
- Index modification.
- Sign modification.
- Variable substitution.

Example:

```lean
-- Original
∀ n : ℤ, Even n → 2 ∣ n

-- Perturbed
∀ n : ℤ, Even n → 3 ∣ n
```

### T2 — Relational and operational errors

Implement:

- Equality to inequality.
- Strict to non-strict inequality and vice versa.
- Inequality direction reversal.
- Addition/subtraction replacement.
- Multiplication/division replacement.
- Max/min replacement where the relevant expressions are identified.

### T3 — Logical structure errors

Implement:

- Universal/existential quantifier changes.
- Implication reversal.
- Conjunction/disjunction replacement.
- Negation insertion/removal.
- Quantifier scope changes.

### T4 — Hypothesis and assumption errors

Implement:

- Hypothesis deletion.
- Hypothesis insertion.
- Hypothesis strengthening.
- Hypothesis weakening.
- Condition modification.

The generator must distinguish between syntactic hypothesis changes and modifications that are actually semantically meaningful.

## 5.3 Perturbation levels

Each transformation should be assigned one of three levels.

| Level | Description |
|---|---|
| P1 | Local modification of one mathematical component |
| P2 | Modification of a mathematical relationship or dependency |
| P3 | Structural modification affecting a larger part of the proposition |

These levels describe the scope of the transformation, not an assumed ordering of semantic severity.

The actual number of modified AST nodes and transformation operations should also be recorded.

### Acceptance criteria

- All seven taxonomy categories are registered.
- T1–T4 have functioning generators.
- Each transformation has unit tests.
- T5–T7 are explicitly marked as pending.
- Generated candidates preserve the original natural-language statement.
- Every candidate has reproducible transformation metadata.
- Unsupported or failed transformations are recorded rather than silently discarded.

# 6. Milestone 2 — Strict semantic validation

**Objective:** Ensure that the primary negative dataset contains Lean-valid statements that are demonstrably semantically different from the original.

This is a critical research requirement.

A syntactic change does not establish semantic unfaithfulness.

Likewise, Lean type-checking alone does not establish semantic non-equivalence.

## 6.1 Validation stages

Every candidate must pass through the following stages.

**Stage 1 — Parsing**

Check whether the modified Lean source parses successfully.

**Stage 2 — Elaboration and type-checking**

Check whether the declaration elaborates successfully in the original environment.

Preserve the same imports, namespaces, definitions, variables, and relevant Mathlib dependencies.

**Stage 3 — Semantic validation**

For original proposition P and perturbed proposition P', attempt to establish:

```lean
¬ (P ↔ P')
```

The exact implementation should account for the relevant local context and declaration environment.

Where appropriate, a counterexample can establish non-equivalence by showing that one direction fails.

**Stage 4 — Validation classification**

Assign one of the following statuses:

| Status | Meaning |
|---|---|
| `confirmed_non_equivalent` | Formal proof of non-equivalence obtained |
| `confirmed_equivalent` | Formal proof of equivalence obtained |
| `unresolved` | Neither equivalence nor non-equivalence established |
| `parse_failed` | Parsing failed |
| `elaboration_failed` | Elaboration or type-checking failed |

The primary unfaithful dataset must contain only `confirmed_non_equivalent` examples.

The primary faithful controls should contain only `confirmed_equivalent` examples or trusted original pairs whose fidelity has been established by the dataset curation protocol.

Unresolved examples must not be silently assigned a negative label.

## 6.2 Important limitation

General semantic equivalence is undecidable.

The implementation must therefore support incomplete validation.

Use:

- Direct Lean proofs.
- Formal counterexample construction.
- Suitable automated procedures for decidable fragments.
- Bounded search where applicable.

A timeout or unsuccessful proof attempt must produce `unresolved`, not a claim of non-equivalence.

Do not use an LLM judgement as a substitute for formal confirmation in the primary strict-validation dataset.

Human review can be used to investigate unresolved cases, but such cases must remain separately labelled unless they receive the required formal validation.

## 6.3 Equivalent perturbation controls

Implement transformations that change Lean syntax while preserving meaning.

Examples include:

- Reordering conjunctions.
- Equivalent logical formulations.
- Equivalent arithmetic formulations where justified.
- Alternative but equivalent quantifier expressions.

Verify equivalence formally.

These controls are necessary to ensure that the probe does not simply detect differences in surface syntax.

### Acceptance criteria

- Every primary negative example has a formal non-equivalence certificate or proof.
- Every generated equivalent control has a formal equivalence certificate or proof.
- Parse failures and elaboration failures are excluded from the primary semantic dataset.
- Unresolved examples are stored separately.
- Validation logs are reproducible.
- The validation protocol is documented in `docs/VALIDATION_PROTOCOL.md`.

# 7. Milestone 3 — Dataset construction

**Objective:** Build harmonised and reproducible datasets from miniF2F and Lean-Workbook.

## 7.1 Source dataset representation

Each original problem must be represented using a common schema.

Example:

```json
{
  "example_id": "minif2f_example_001",
  "dataset": "miniF2F",
  "dataset_version": "recorded_version",
  "natural_language": "...",
  "lean_statement": "...",
  "lean_environment": "...",
  "lean_version": "...",
  "mathlib_version": "..."
}
```

Do not assume all source records have identical fields. Preserve relevant original metadata.

## 7.2 Perturbation representation

Every generated candidate must include:

```json
{
  "example_id": "minif2f_example_001",
  "perturbation_id": "unique_id",
  "dataset": "miniF2F",
  "taxonomy": "T1",
  "subtype": "constant_replacement",
  "level": "P1",
  "original_lean": "...",
  "perturbed_lean": "...",
  "transformation_seed": 42,
  "parse_status": "success",
  "elaboration_status": "success",
  "semantic_validation": "confirmed_non_equivalent",
  "label": 0
}
```

The binary label convention must be consistent:

- `1`: faithful.
- `0`: unfaithful.

Validation status must remain a separate field.

## 7.3 Pilot sampling

Initially, create a deterministic subset of each dataset.

Recommended initial target:

- Approximately 50–100 original problems from miniF2F.
- Approximately 200–500 original problems from Lean-Workbook.

These are engineering targets, not assumptions about the number of valid examples available.

Select problems across mathematical topics where possible.

Use a fixed sampling seed.

Generate multiple candidate perturbations per original example, but do not require every transformation to succeed.

The agent should report actual successful counts rather than attempting to force a target dataset size by admitting unresolved examples.

## 7.4 Dataset splitting

Split original problems before generating or distributing their perturbations.

All variants of the same original problem must remain in the same split.

Use:

- Training: 70%.
- Validation: 15%.
- Test: 15%.

Stratify by source dataset and, where feasible, mathematical topic.

Keep the split assignment fixed across all experimental conditions.

Avoid putting equivalent controls or perturbations of a training example into the test set.

## 7.5 Dataset statistics

Produce a report with:

- Number of source examples.
- Number of original faithful pairs.
- Number of generated candidates.
- Number of candidates per taxonomy.
- Number per subtype.
- Number per perturbation level.
- Parse success rate.
- Elaboration success rate.
- Confirmed equivalence count.
- Confirmed non-equivalence count.
- Unresolved count.
- Final train/validation/test counts.

### Acceptance criteria

- Both datasets load through the same interface.
- Every example has a stable source ID.
- All splits are reproducible.
- No source problem leaks across splits.
- Every example has an explicit validation status.
- Dataset statistics are automatically generated.

# 8. Milestone 4 — Activation extraction

**Objective:** Extract internal representations for faithful and unfaithful NL–Lean pairs using the existing model.

## 8.1 Primary input format

Use the existing auto-formaliser model and prompt infrastructure.

The primary retrospective input should contain:

```text
Natural language statement:
[original natural-language problem]

Lean formalisation:
[candidate Lean statement]
```

Use a consistent prompt for faithful, unfaithful, and equivalent-control examples.

Do not include the perturbation taxonomy, subtype, validation status, or label in the model input.

These fields are experimental metadata only.

## 8.2 Activation extraction

Extract the hidden state at the final input token after the complete NL–Lean pair has been processed.

Extract representations from all relevant transformer layers.

Record:

- Model checkpoint.
- Prompt template.
- Tokenizer version.
- Input token IDs.
- Final input token position.
- Layer index.
- Hidden-state dimension.
- Dataset ID.
- Original problem ID.
- Perturbation ID.
- Label.
- Validation status.

The primary activation should be the final input token representation.

Additional pooling strategies can be investigated later, but must not replace the primary setup.

## 8.3 Caching

Cache activations to avoid repeated model inference.

A cache entry must be associated with a hash of:

- Model checkpoint.
- Input text.
- Tokenizer.
- Prompt template.
- Layer configuration.

Never reuse activations across incompatible model or prompt configurations.

### Acceptance criteria

- Activations can be extracted for all pilot examples.
- Faithful and perturbed inputs use identical templates.
- The correct final input token is selected.
- All relevant layers are available.
- Caching is reproducible.
- No experimental labels are included in the model prompt.

# 9. Milestone 5 — Probe training

**Objective:** Implement the two principal probing settings.

## 9.1 Probe architecture

Start with a logistic-regression or equivalent linear probe:

\[
p(y=1\mid h)=\sigma(Wh+b)
\]

where:

- h is the selected model activation.
- W is the learned weight matrix.
- b is the bias.
- y=1 denotes faithfulness.

Use a linear probe as the primary architecture.

A small MLP may be implemented as a secondary comparison, but should not delay the primary experiment.

## 9.2 Setting A — Taxonomy-specific probes

Train one probe per taxonomy category.

For each category T_i:

```text
Training data:
    Faithful original examples
    Confirmed non-equivalent T_i perturbations

Validation data:
    Faithful original examples
    Confirmed non-equivalent T_i perturbations

Test data:
    Faithful original examples
    Confirmed non-equivalent T_i perturbations
```

Train seven independent probes in the full implementation.

In the pilot, train probes for T1–T4.

The faithful reference pool and data-splitting policy should be consistent across categories.

## 9.3 Setting B — Joint taxonomy probe

Train one probe using all available taxonomy categories.

```text
Training data:
    Faithful original examples
    T1 perturbations
    T2 perturbations
    T3 perturbations
    T4 perturbations
    ...
    T7 perturbations
```

In the pilot, use T1–T4.

Use the same architecture, activation extraction procedure, and train/validation/test splits as Setting A.

The main comparison should isolate the effect of training-data composition.

## 9.4 Class balance

The agent should report class distributions.

Use controlled sampling or class weighting to prevent the model from exploiting class imbalance.

For the joint setting, also report the contribution of each taxonomy category.

Where possible, balance the negative examples across taxonomy categories.

## 9.5 Cross-taxonomy evaluation

Implement an additional evaluation condition.

Train on a subset of categories and test on unseen categories.

For example:

```text
Training:
    T1, T2, T4

Testing:
    T3
```

Repeat with several category combinations.

This evaluates whether probes identify a general semantic consistency signal rather than memorising particular perturbation patterns.

Do not treat this as equivalent to the joint training experiment.

### Acceptance criteria

- Seven category-specific training configurations are supported.
- One joint training configuration is supported.
- Pilot experiments run for T1–T4.
- The same probe architecture and evaluation protocol are used in both settings.
- Class distributions are documented.
- Cross-taxonomy evaluation works.
- Training configurations and random seeds are saved.

# 10. Milestone 6 — Evaluation and reporting

**Objective:** Produce reproducible results and analyse the scientific questions.

## 10.1 Primary metrics

Report:

- Accuracy.
- Precision.
- Recall.
- F1.
- AUROC.
- AUPRC.

Report per-category results, not just aggregate performance.

Include confidence intervals where feasible, using repeated seeds or suitable resampling at the original problem level.

## 10.2 Required experiments

| Experiment | Training | Evaluation |
|---|---|---|
| A1 | T1-specific | T1 |
| A2 | T2-specific | T2 |
| A3 | T3-specific | T3 |
| A4 | T4-specific | T4 |
| B1 | Joint T1–T4 | Joint T1–T4 |
| C1 | Selected categories | Unseen category |
| C2 | Equivalent controls | Faithfulness classification |
| D1 | miniF2F | miniF2F |
| D2 | Lean-Workbook | Lean-Workbook |
| D3 | miniF2F | Lean-Workbook |
| D4 | Lean-Workbook | miniF2F |

D3 and D4 should be reported as cross-dataset generalisation experiments, with appropriate consideration of dataset overlap and contamination.

## 10.3 Layer-wise analysis

For every principal experiment:

- Evaluate early layers.
- Evaluate middle layers.
- Evaluate late layers.
- Evaluate the final layer.

Produce a layer-wise performance plot.

The purpose is to investigate where information about faithfulness is most accessible.

## 10.4 Control experiments

At minimum, include:

**Control A — Equivalent transformations**

The probe should not systematically classify semantically equivalent transformations as unfaithful simply because the Lean syntax has changed.

**Control B — Matched distributions**

Check whether faithful and unfaithful examples differ systematically in token count, numbers, operators, or expression structure.

**Control C — Source-level splitting**

Confirm that variants of the same original statement never cross data splits.

**Control D — Metadata exclusion**

Confirm that perturbation labels and taxonomy identifiers are not included in model inputs or probe features.

## 10.5 Result storage

Save each experiment in a structured format.

Example:

```json
{
  "experiment_id": "A1_T1_linear_layer12_seed42",
  "setting": "taxonomy_specific",
  "taxonomy": "T1",
  "dataset": "miniF2F",
  "model_checkpoint": "existing_checkpoint",
  "layer": 12,
  "probe_type": "linear",
  "seed": 42,
  "accuracy": 0.0,
  "precision": 0.0,
  "recall": 0.0,
  "f1": 0.0,
  "auroc": 0.0,
  "auprc": 0.0
}
```

The values above are placeholders. The agent must calculate actual results.

Produce:

- CSV result tables.
- JSON experiment metadata.
- Layer-wise plots.
- Confusion matrices.
- Taxonomy comparison plots.
- Cross-dataset comparison tables.
- A consolidated experimental report.

# 11. Experiment configuration

All experiments should be configurable without modifying source code.

Suggested configuration:

```yaml
project:
  name: lean_faithfulness_probing
  seed: 42

model:
  source: existing
  checkpoint: EXISTING_CHECKPOINT
  prompt_template: retrospective_pair
  activation_position: final_input_token
  extract_all_layers: true

datasets:
  - name: miniF2F
    version: EXISTING_VERSION
    pilot_size: 100

  - name: Lean-Workbook
    version: EXISTING_VERSION
    pilot_size: 500

taxonomy:
  categories:
    - T1
    - T2
    - T3
    - T4
    - T5
    - T6
    - T7

  pilot_categories:
    - T1
    - T2
    - T3
    - T4

  perturbation_levels:
    - P1
    - P2
    - P3

validation:
  strict: true
  require_lean_parse: true
  require_elaboration: true
  require_formal_non_equivalence: true
  require_formal_equivalence_for_controls: true
  unresolved_policy: exclude_from_primary_dataset
  llm_judging_as_certificate: false

splitting:
  train: 0.70
  validation: 0.15
  test: 0.15
  group_by: original_example_id

probe:
  architecture: linear
  random_seeds:
    - 42
    - 123
    - 456

  settings:
    - taxonomy_specific
    - joint

  evaluate_all_layers: true

evaluation:
  metrics:
    - accuracy
    - precision
    - recall
    - f1
    - auroc
    - auprc

  cross_taxonomy: true
  cross_dataset: true
  equivalent_controls: true
```

All placeholder values referring to the existing repository must be resolved during Milestone 0.

# 12. Reproducibility requirements

The agent must enforce the following requirements throughout development.

1. Every perturbation must be reproducible from its original example, transformation configuration, and seed.
2. Every experiment must have a saved configuration.
3. Every dataset must have a version identifier and generation manifest.
4. Every activation must be traceable to its original input.
5. Every probe must be traceable to its training dataset, model checkpoint, layer, and random seed.
6. Data splits must remain stable across experimental conditions.
7. Failed validation attempts must be recorded.
8. No unresolved examples may enter the primary negative dataset.
9. No test-set information may be used for training or hyperparameter selection.
10. All results must be regenerable from saved configurations and cached artifacts.

# 13. Milestone completion criteria

The following table defines the project checkpoints.

| Milestone | Required deliverable | Completion condition |
|---|---|---|
| M0 | Repository audit | Existing model and data pipeline understood |
| M1 | Perturbation engine | T1–T4 implemented and tested; T5–T7 registered |
| M2 | Validation framework | Formal equivalence/non-equivalence validation working |
| M3 | Pilot dataset | Both datasets processed and splits generated |
| M4 | Activation dataset | Faithful and perturbed activations extracted |
| M5 | Probe implementation | Both training settings operational |
| M6 | Experimental report | Metrics, controls, plots and reproducibility information generated |

A milestone should not be marked complete merely because its scripts execute. Its acceptance criteria must be satisfied.

# 14. Pilot definition of done

The pilot is considered successful when all of the following conditions hold:

- The existing model is integrated without replacing the checkpoint.
- Both miniF2F and Lean-Workbook are supported.
- The seven-category taxonomy is implemented as a registry.
- T1–T4 perturbation generators are operational.
- Lean parsing and elaboration validation work.
- Strict formal semantic validation is operational.
- The primary negative dataset contains only formally confirmed non-equivalent examples.
- Equivalent perturbation controls are available.
- Data splits are source-problem-disjoint.
- Activations are extracted and cached.
- Taxonomy-specific probes can be trained.
- A joint probe can be trained.
- Cross-taxonomy and cross-dataset evaluation are implemented.
- The complete experimental report can be regenerated.

Importantly, the pilot does not need to achieve a particular probe accuracy to be considered technically successful. A low score is a valid scientific result. The purpose of the pilot is to establish a trustworthy experimental pipeline.

# 15. Instructions to the coding agent

Work incrementally.

**Do not implement the entire project in one step.**

For each milestone:

1. Inspect the existing code.
2. Propose the implementation changes.
3. Implement the changes.
4. Add unit and integration tests.
5. Run the tests.
6. Produce a short milestone report.
7. Identify unresolved issues.
8. Wait for approval before undertaking major architectural changes.

Prioritise correctness, reproducibility, and clear experimental provenance over speed or dataset size.

Do not silently modify original dataset statements.

Do not invent validation results.

Do not classify an unresolved perturbation as unfaithful.

Do not use model-generated semantic judgements as formal proof.

Do not change the model checkpoint or prompt template without documenting the change.

Do not optimise probe performance by using information unavailable at inference time.

If a transformation cannot be implemented reliably, report the limitation and continue with the remaining categories.

The first action should be **Milestone 0: Repository audit and baseline reproduction**. Do not begin generating the full perturbation dataset before the existing infrastructure and validation environment have been inspected.

---

# 16. Expected final research artifacts

At completion, the project should produce:

1. A documented seven-category taxonomy.
2. A modular Lean perturbation engine.
3. A strict semantic validation framework.
4. A versioned perturbed miniF2F dataset.
5. A versioned perturbed Lean-Workbook dataset.
6. A faithful and equivalent-transformation control dataset.
7. Cached model activations.
8. Seven taxonomy-specific probes.
9. One joint probe.
10. Cross-taxonomy and cross-dataset evaluation results.
11. Reproducible experiment configurations.
12. A consolidated research report with tables and visualisations.

**Overarching research objective:**

Determine whether auto-formalisers encode an accessible representation of semantic faithfulness between natural-language mathematical statements and Lean formalizations, and whether this representation generalises across different categories of semantic unfaithfulness.


