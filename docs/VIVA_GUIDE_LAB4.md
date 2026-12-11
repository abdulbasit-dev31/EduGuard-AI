# EduGuard AI | AIC380 Lab 4 Viva

## 30-second opening

Lab 3 showed three weaknesses: the minority **Enrolled** class was poorly recalled, the 1D-CNN depended on the arbitrary order of encoded columns, and the dense models over-fitted. In Lab 4 I designed **EduGuard SG-FusionNet**. It groups the 36 raw fields into 8 meaningful groups, turns each group into a token, lets multi-head self-attention learn how the groups interact, fuses that with a small residual dense branch through a learned gate, and trains with a class-balanced focal loss. A 5-variant ablation (also repeated over 5 seeds) measures what each part contributes. All five models are compared on the same locked test split with the same `src/metrics.py`, and `src/inference.py` predicts from saved weights only, with SHAP explanations.

## Five-minute live check

| Time | Show |
| --- | --- |
| 0:00-1:00 | `python src/inference.py` from the project root. Point to prediction, confidence, `latency_ms`, the SHAP fields and the final "Decoupling check passed" line. |
| 1:00-2:00 | Open `src/inference.py`: `ModelPredictor` only reads `saved_models/proposed/best_model.pt`, the manifest and `saved_models/preprocessors/`. No training loop, no `data_pipeline` import, never opens `data/raw/data.csv`. |
| 2:00-3:00 | Open `experiments/figures/lab4_architecture.png` and explain the two branches and the shapes `[B, 129] -> [B, 8, 32] -> [B, 9, 32] -> [B, 32] -> [B, 3]`. |
| 3:00-4:00 | Open `experiments/lab4_master_comparison.csv` and `lab4_ablation_table.csv`. Give the Macro-F1 of the best baseline and of SG-FusionNet, and the biggest ablation drop. |
| 4:00-5:00 | Show one failure case from the report and its root cause, then the module you wrote and its Git commits. |

## Numbers to remember

| Item | Value |
| --- | --- |
| Parameters | SG-FusionNet 52,099 (MLP 75,523; Residual MLP 215,811) |
| Tuned settings (validation only) | token dim 32, 4 heads, 2 layers, dropout 0.20, focal gamma 1, beta 0.999 |
| Saved checkpoint | epoch 10 of 35, validation Macro-F1 0.739 |
| Test Macro-F1 (seed 42) | ours 0.705; Residual MLP 0.701; MLP 0.697; 1D-CNN 0.665; TabNet 0.623 |
| Test ROC-AUC / PR-AUC | ours 0.885 / 0.769 (best baseline 0.875 / 0.750) |
| Enrolled F1 | ours 0.510 (best baseline 0.485): 65 of 119 Enrolled correct vs 51 for Residual MLP |
| Trade-off | Dropout recall 0.718 vs 0.779 for Residual MLP; accuracy 0.756 vs 0.768 |
| 5-seed Macro-F1 | ours 0.719 +/- 0.013; MLP 0.707; Residual MLP 0.696; 1D-CNN 0.681; TabNet 0.642 |
| Ablation (5-seed) | B attention -0.013 Macro-F1; D focal loss -0.055 Enrolled recall; C dense branch -0.050 Dropout recall; E grouping -0.024 Dropout recall |

## Short answers

**What is new compared with the baselines?** Four things, each with its own ablation: (1) semantic group tokenizer (E), (2) multi-head self-attention across groups (B), (3) residual dense branch with gated fusion (C), (4) class-balanced focal loss (D).

**Why group the features?** One-hot columns of one field, or the six curricular-unit fields of one semester, describe one concept. A token per concept lets attention compare concepts (e.g. "second semester" with "finances") instead of unrelated neighbouring columns, which is what the 1D-CNN did.

**What does the CLS token do?** It is a learnable vector placed before the 8 group tokens. Through attention it gathers information from all groups; its final state is the attention branch's summary `z_att` of shape `[B, 32]`.

**How does multi-head attention work here?** Each of the 9 tokens produces query, key and value vectors. Softmax of query-key dot products (scaled by 1/sqrt(8)) gives a `[9, 9]` weight matrix per head (4 heads), so the weights have shape `[B, 4, 9, 9]`. Each token becomes a weighted sum of values. The weights depend on the student, unlike a fixed dense layer.

**What is the gate?** `g = sigmoid(W [z_att ; z_dense] + b)` with shape `[B, 32]`. The fused vector is `g * z_att + (1 - g) * z_dense`, so the network decides per student and per channel how much to trust each branch.

**Why the class-balanced focal loss?** Enrolled is 18% of students. The class weight `(1 - beta) / (1 - beta^n_c)` raises the minority class, and the focal factor `(1 - p_true)^gamma` reduces the loss of students that are already easy, so learning focuses on the confusing Enrolled/Dropout/Graduate boundary.

**How were the hyper-parameters chosen?** `python -m src.tune_proposed` trains 16 settings x 3 seeds on the training split and ranks them by mean validation Macro-F1. It never loads the test split. The winner is written to `configs/config.yaml`.

**What makes the ablation controlled?** Same split, same preprocessor, same seed (42), same optimizer, schedule and early stopping; each variant removes one component. The extra 5-seed run shows whether a difference is larger than seed noise.

**Is the improvement significant?** Look at `experiments/lab4_bootstrap.json`: a paired bootstrap resamples test students 2,000 times and reports the 95% interval of the Macro-F1 difference and the probability that SG-FusionNet is better.

**In the seed-42 ablation table every variant is slightly better than A. Doesn't that mean the components are useless?** No. With 664 test students a single run moves by about +/-0.02 Macro-F1 just from the random seed. That is why every variant was repeated with seeds 42-46 and compared seed by seed. Over 5 seeds, removing attention lowers Macro-F1 in 4 of 5 seeds, plain cross-entropy lowers Enrolled recall in 4 of 5 seeds, and removing the dense branch lowers Dropout recall in 4 of 5 seeds. The report states this openly instead of hiding the seed-42 result.

**Your gain over Residual MLP is only +0.004. Is that real?** On one seed it is not statistically significant (bootstrap P = 0.59, and the 95% interval includes 0). The fair test is the 5-seed comparison, where SG-FusionNet has the best mean Macro-F1 (0.719 vs 0.707 for the best baseline) and the best Enrolled F1. Its clearest benefits are the minority class, ROC/PR-AUC and interpretability with 4x fewer parameters than Residual MLP.

**Why SHAP and how is it computed?** SHAP gives each input field an additive contribution to the predicted probability. We use GradientExplainer (expected gradients) with 100 fixed training rows as reference. Contributions of all one-hot columns of a field are summed so the explanation uses the 36 original fields.

**Why is the explanation additive?** SHAP values satisfy local accuracy: base value + sum of contributions = predicted probability (approximately, because expected gradients is a sampled estimate). The inference output prints both numbers so you can check.

**Is latency fair?** All five models are timed by the same `latency_ms` function on the same CPU, one thread, one encoded row, 20 warm-ups and 300 calls, median of 5 interleaved repeats. End-to-end latency in `inference.py` also includes preprocessing the raw record.

**What does `weights_manifest.json` contain now?** The four Lab 3 baselines (unchanged), a `proposed` entry (file, size, SHA-256, epoch, validation Macro-F1, configuration, preprocessor checksums, environment) and an `ablations` entry with every ablation checkpoint.

**What are the limitations?** One institution, historical data, first-year features only, and a 664-student test set where one more correct Enrolled student changes Macro-F1 by about 0.003.
