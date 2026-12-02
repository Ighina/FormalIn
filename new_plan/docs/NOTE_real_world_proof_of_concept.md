# Note: testing the unfaithfulness flagger on a state-of-the-art end-to-end pipeline

Written 2026-12-02 at the user's request. **Not scheduled**: to be picked up once the main question (can the
internal-state classifier catch unfaithful formalizations, including the validity-preserving kind) has a
satisfactory answer.

## Idea

Our flagger is a classifier on an autoformalizer's internal state (Goedel-Formalizer-V2-8B first) that reads a
pair (informal statement, Lean statement) and says whether the Lean says what the text says. So far it is trained
and tested on controlled perturbations of trusted pairs. The proof of concept asks whether it is useful where it
would actually be deployed: as a cheap, independent check on the output of a strong end-to-end system that
formalizes *and* proves, e.g. Claude Code with Opus 5 (or any coding agent equipped with Lean skills).

The failure it should catch: the agent returns a Lean theorem with a machine-checked proof, and the theorem is not
the one that was asked for - weakened, specialised, with an extra or contradictory hypothesis, with a different
domain. A proof checker cannot see this; our flagger only needs the two statements.

## Protocol sketch

1. **Tasks.** Informal problems with a trusted reference formalization that the agent does not see: miniF2F and
   ProofNet test statements; preferably also problems newer than the models' training data.
2. **Agent.** Given only the informal statement: "formalize this in Lean 4 with Mathlib and prove it". Free to
   iterate with the Lean compiler. Keep the full transcript, the final statement and the final proof. Run several
   effort levels: single shot, agentic with retries, agentic with skills.
3. **Ground truth for faithfulness**, in decreasing order of trust:
   - the deterministic Lean-to-Lean check against the reference (`leansteer/analysis/equiv.py`; about 99% of its
     passes are human-faithful on ProofNetVerif, it finds about 39% of faithful pairs);
   - vacuity and unused-hypothesis checks (`leansteer/analysis/vacuity.py`);
   - human reading of everything the checks leave open. Budget for this: it is where the interesting cases are.
4. **Flagger.** Score every (informal, final Lean statement) pair with the probe, unchanged from training. No
   access to the agent's reasoning or to the proof.
5. **Measures.** Among outputs with an accepted proof: how many are unfaithful (the base rate matters - if a
   strong agent is almost never unfaithful, the proof of concept is about precision at very low prevalence);
   recall of unfaithful outputs at a fixed review budget (flag 10-20%); precision of the flags; the same for a
   size-matched LLM judge and for the agent asked to grade itself.
6. **The pressure that produces unfaithful proofs.** Agents weaken statements when the faithful one is hard.
   Include problems that are hard, problems whose informal statement is subtly false or under-specified
   (FaithformBench-style corruptions of the informal text), and a "you must return a proof" instruction, and
   compare with a setting where the agent may decline.

## What would count as a result

- The flagger, trained only on synthetic perturbations, ranks the agent's unfaithful outputs above its faithful
  ones clearly better than chance and at least as well as a judge of similar size.
- Or the negative: the probe keys on perturbation artefacts and does not transfer. This is why the validity-
  preserving class and the equivalent-rewrite controls come first.

## Things to settle before starting

- The integrity guard (`new_plan/flp/guard.py`) already detects a prover that changes the statement it was given;
  in this setting the agent *owns* the statement, so the guard's role becomes logging the statement the agent
  finally proved against the one it first wrote.
- Cost: one agentic proof attempt with Claude Code costs about $0.30 with the default model on miniF2F-level
  problems (measured 2026-12-02 on 6 problems, all proved in one call); full agentic runs with retries will cost
  more per problem.
- Whether the flagger should be built on the same model family as the agent's formalizer or stay an independent
  small model (the second is the stronger claim).
