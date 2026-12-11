# EduGuard AI | AIC380 Lab 3 Viva

## 30-second opening

I predict three student outcomes from UCI 697 records available through the first academic year. I used a fixed, stratified split and fitted the encoder and scaler on training data only. I trained MLP, Residual MLP, 1D-CNN and TabNet, selected each checkpoint using validation Macro-F1, and benchmarked the reloaded weights on a held-out test set. The per-class results show where the models need improvement.

## Five-minute live check

| Time | Show |
| --- | --- |
| 0:00–1:00 | Run `python -m src.baselines.verify_weights` from the project root, or run the notebook's **Reload saved checkpoints** cell. Point to the four passing checks and example predictions. |
| 1:00–2:00 | Open `saved_models/weights_manifest.json`. Show a filename, input width, parameter count, best validation epoch and SHA-256. |
| 2:00–3:00 | Open `experiments/split_verification.json` and the saved split. Show the split counts, zero overlap and the training-row count used by preprocessing. |
| 3:00–4:00 | Open `experiments/lab3_baselines_table.csv` and the confusion matrices. Give the top test Macro-F1 and Enrolled recall from the current run. |
| 4:00–5:00 | Explain the weakest outcome class and one proposed Lab 4 change. Point to the module you personally worked on and its Git commits. |

## Short answers

**What is the input?** A batch of float32 rows. Report the exact width shown by `split_verification.json`. The CNN adds the channel axis.

**What is the output?** Three logits per student in class-map order. Softmax converts them to probabilities. The largest probability gives the predicted class.

**How does cross-entropy work?** It penalizes the model when it assigns low probability to the true class. PyTorch computes this from logits and integer labels. TabNet also encourages sparse feature masks.

**What is stratification?** It keeps the Dropout, Enrolled and Graduate proportions similar in all three splits. A fixed seed lets us repeat the procedure.

**How do you prevent leakage?** The scaler and category vocabulary are fitted on the training rows. Validation selects checkpoints. Test rows are held out for the final benchmark. Identical raw records stay in the same split.

**How does Lab 4 reuse the test set?** Use the original `split_indices.json`, which includes the source CSV hash and the exact row IDs. Reuse the same metrics module.

**Why Macro-F1?** Compute F1 for each class from precision and recall, then average the three. Every class has an equal vote even when Enrolled has fewer students.

**How do you read the confusion matrix?** Rows are actual classes. Columns are predictions. The diagonal contains correct classifications. A row divided by its total gives class recall on the diagonal.

**How do the four models differ?** MLP uses standard dense layers, Residual MLP adds skip connections, 1D-CNN scans neighboring encoded columns, and TabNet selects a sparse set of features at each decision step.

**What does early stopping monitor?** Validation Macro-F1. Each best score saves a checkpoint. After 25 epochs without improvement the software stops that training run.

**What does latency include?** The forward pass for one already-encoded row on one CPU thread. The benchmark warms up 20 times and averages 300 calls.

**What should Lab 4 try?** Test class-balanced loss for Enrolled, group academic and context features, and check each change in an ablation. Use the same test split and benchmark.

**Can the model work on enrollment day?** It uses second-semester inputs. An enrollment-day system would need a separate earlier-feature experiment.

## Before the viva

Keep a copy of the verified project ZIP and note the scores from your own benchmark CSV. The Lab Terminal web demo is a later course milestone.
