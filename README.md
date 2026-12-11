# EduGuard AI | AIC380 Lab 3 + Lab 4

EduGuard AI predicts whether a student will **Dropout**, stay **Enrolled** or **Graduate**, using the 36 fields of the public UCI 697 dataset (4,424 students). It uses one locked 70/15/15 split (3,096 / 664 / 664, seed 42).

- **Lab 3 (`v1.0-lab3`):** the data pipeline and four PyTorch baselines: MLP, Residual MLP, 1D-CNN and TabNet.
- **Lab 4 (`v2.0-lab4`):** the proposed model **EduGuard SG-FusionNet**, an ablation study, a unified comparison, and a standalone inference engine with SHAP explanations.

## Lab 4 results (identical 664-student test set, `src/metrics.py`)

| Model | Params (M) | Acc | Macro-P | Macro-R | Macro-F1 | ROC-AUC | PR-AUC | Enrolled F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | 0.076 | 0.758 | 0.701 | 0.693 | 0.697 | 0.875 | 0.735 | 0.485 |
| Residual MLP | 0.216 | **0.768** | **0.706** | 0.697 | 0.701 | 0.872 | 0.750 | 0.460 |
| 1D-CNN | 0.048 | 0.717 | 0.663 | 0.670 | 0.665 | 0.856 | 0.713 | 0.435 |
| TabNet | 0.036 | 0.730 | 0.665 | 0.620 | 0.623 | 0.832 | 0.680 | 0.301 |
| **SG-FusionNet (ours)** | 0.052 | 0.756 | **0.706** | **0.707** | **0.705** | **0.885** | **0.769** | **0.510** |

The single-seed gain over Residual MLP is small and not statistically significant (paired bootstrap P = 0.59). To compare fairly, every model was retrained with 5 seeds (42–46). SG-FusionNet had the best mean on every metric:

| Model | Macro-F1 | Accuracy | ROC-AUC | PR-AUC | Enrolled F1 |
| --- | --- | --- | --- | --- | --- |
| MLP | 0.707 ± 0.012 | 0.765 | 0.884 | 0.758 | 0.498 |
| Residual MLP | 0.696 ± 0.016 | 0.761 | 0.882 | 0.749 | 0.466 |
| **SG-FusionNet** | **0.719 ± 0.013** | **0.766** | **0.888** | **0.767** | **0.523** |

The full table, with all four baselines, is in `experiments/lab4_seed_robustness.csv`.

### Architecture (52,099 parameters)

1. **Semantic group tokenizer.** The 36 raw fields form 8 domain groups: semester 1, semester 2, prior education, financial, demographic, enrollment, family and macro-economy. Each group becomes one 32-d token.
2. **Group attention.** A CLS token plus 2 pre-LayerNorm Transformer blocks (4-head self-attention) model the interactions between groups.
3. **Global view.** A residual dense branch reads all 129 encoded columns.
4. **Fusion.** A sigmoid gate mixes the two views for each student, then a small classification head predicts the class.
5. **Loss.** Training uses a class-balanced focal loss (β = 0.999, γ = 1) to help the weak Enrolled class.

Hyper-parameters were chosen on validation data only (`experiments/lab4_validation_tuning.csv`).

### Ablation (5-seed mean change when a component is removed)

| Variant | What changes | Main effect |
| --- | --- | --- |
| B | multi-head self-attention removed | Macro-F1 −0.013 (4/5 seeds) |
| C | residual dense branch + gate removed | Dropout recall −0.050 (4/5 seeds) |
| D | plain cross-entropy instead of CB-Focal | Enrolled recall −0.055 (4/5 seeds) |
| E | contiguous column chunks instead of semantic groups | Dropout recall −0.024 (4/5 seeds) |

The required seed-42 table is in `experiments/lab4_ablation_table.csv`.

## Run it on Google Colab

Open `EduGuard_AI_Lab4_Colab.ipynb` in Colab (File → Upload notebook) and set `REPO_URL` to your public GitHub repository. Alternatively, leave `REPO_URL` empty and upload the project ZIP when the notebook asks for it. Then choose Runtime → Run all.

- **`RETRAIN = False` (default):** reuses the trained weights stored in the repository.
- **`RETRAIN = True`:** retrains SG-FusionNet and all 25 ablation runs from scratch (CPU, roughly 20–40 minutes).

The last cell downloads the PDF report and a ZIP of all outputs.

## Run locally

Use Python 3.11–3.13 in a virtual environment. A CPU is sufficient.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# Lab 3 (already done; checkpoints are in the repository)
python -m src.baselines.verify_weights          # reloads the 4 baselines and reproduces their test scores

# Lab 4
python -m src.tune_proposed                     # optional: validation-only sweep (48 runs)
python -m src.train_proposed                    # Task 1: saved_models/proposed/best_model.pt
python -m src.architecture_diagram              # Task 1: layer-by-layer diagram with tensor shapes
python -m src.ablation_study                    # Task 2: 5 variants x 5 seeds (add --from-saved to re-score saved weights)
python -m src.seed_robustness                   # optional: 5-seed retraining of the baselines
python -m src.evaluate_lab4                     # Task 3: master table, confusion/ROC/PR, SHAP, failure audit
python src/inference.py                         # Task 4: standalone inference on samples/unseen_student.json
python -m src.report_lab4                       # Lab4_Experiment_Ablation_Report.pdf
```

### Inference engine (Task 4)

`src/inference.py` defines `ModelPredictor`. It loads **only** `saved_models/proposed/best_model.pt` and `saved_models/preprocessors/`, and it verifies their SHA-256 checksums against `saved_models/weights_manifest.json`. It contains no training or dataset-loading code.

```bash
python src/inference.py --input samples/unseen_student.json --plot experiments/figures/lab4_inference_example.png
python src/inference.py --input samples/unseen_students.csv --no-explain
```

```python
from src.inference import ModelPredictor
predictor = ModelPredictor()
result = predictor.predict({...36 raw UCI fields...})
# {'prediction': 'Dropout', 'confidence': 0.93, 'probabilities': {...}, 'latency_ms': ..., 'explanation': {...}}
```

## Repository map

| Item | Location |
| --- | --- |
| Configuration (Lab 3 + Lab 4 settings) | `configs/config.yaml` |
| Data pipeline, saved preprocessor, locked split | `src/data_pipeline.py`, `saved_models/preprocessors/` |
| Lab 3 baselines and shared trainer | `src/baselines/`, `saved_models/baselines/` |
| Proposed model and loss | `src/proposed_model.py`, `src/losses.py` |
| Training and validation tuning | `src/train_proposed.py`, `src/tune_proposed.py` |
| Ablation study (25 checkpoints) | `src/ablation_study.py`, `saved_models/ablations/` |
| Unified evaluation, SHAP, failure audit | `src/evaluate_lab4.py`, `src/explainability.py`, `src/metrics.py` |
| Seed robustness | `src/seed_robustness.py` |
| Standalone inference | `src/inference.py`, `samples/` |
| Weights, hashes, provenance | `saved_models/weights_manifest.json` |
| Result tables and figures | `experiments/lab4_*.csv`, `experiments/lab4_*.json`, `experiments/figures/lab4_*.png` |
| Reports | `Lab3_Technical_Report.pdf`, `Lab4_Experiment_Ablation_Report.pdf` |
| Viva notes | `docs/VIVA_GUIDE.md`, `docs/VIVA_GUIDE_LAB4.md` |
| Colab notebook | `EduGuard_AI_Lab4_Colab.ipynb` |

## Data and release

The data is the UCI *Predict Students' Dropout and Academic Success* dataset ([doi:10.24432/C5MC89](https://doi.org/10.24432/C5MC89), CC BY 4.0); attribution is in `data/README.md`.

The Lab 4 release tag is **`v2.0-lab4`**. Each member should commit their own part so that the Git history shows individual authorship. During the live check, run `python src/inference.py` from the repository root.
