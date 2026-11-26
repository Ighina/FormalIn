# Experiments (Iteration 2)
This markdown file describes the experiments and task that you need to complete in this iteration of the project.

## Task 1
You need to create a clean artifact called FormalIn, which will contain all the main results and parameters that will go on and inform the main body of the paper. Such results and parameters are:
1) Probing fitting setting:
- The initial dataset (for now FaithformBench, but if it will switch, this will need to change).
- The number of steps used to train the probes: create two heatmaps one for training and one for test and the idea on one side the natural language status (perturbed/unperturbed) and on the other side the different outcomes (Proved, Refuted, Failed), so that we know the labels distributions for training and test. Also include any validation percentage that was used (more on that later).
- The selected layers and attention heads (more on this later).
- The classification model used and its hyperparameters.

2) Probing results of the best performing method (on test set) on FaithformBench in terms of AUC, with baseline comparison (same budget LLMs and fitted ModernBERT). Use a table for this.

3) Goedel recall-cost curve of using learned sycophantic direction to gate sycophantic cases (do not include all the AFs for now) against the baselines (same as above).

4) Leave a steering section heading as a placeholder without the actual results for now.

This page should be a clean readout of the main results that we want to report and, as such, it won't include the full details, but just the most salient ones. Also, consider that for the best probing results, you will need to carry out the experiments from Task 2 first. Keep all the full information in LeanSteer artifact as usual.

## Task 2
We need to establish the best probing method. To do so, do the following:

- perform a sweep over model: linear classifier vs. MLP (2 layers), with tuning of different hyperparameters on validation set
- Choose the relevant hyper-parameters for the model internals (layer, attention heads, etc.)

Both the choices above need to be performed against a held-out validation set from the training set. DO NOT DIVIDE THE DATA BY AF: those parameters should be shared by every AF model used! Stratify the validation set accordingly.

## Task 3
Steering: investigate the literature on steering, identifying up to 5 methods that might be relevant for us to perform causal and behavioural experiments after this iteration.
