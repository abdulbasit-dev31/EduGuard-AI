# EduGuard AI | Lab Terminal demo and viva guide (v3.0-terminal)

This is the team's script for the class demo and the defense. The rubric weights: Web 25 %, Model and benchmark 25 %, Ablation and error analysis 15 %, Code and report 10 %, Viva and stress test 25 %.

## Before the session (10 minutes earlier)

1. Double-click `run_app.bat` (or run `python app/run.py`). The browser opens `http://127.0.0.1:8000`.
2. Check the bottom of the menu: a green dot and **"Ready"**. If the dot is red, read the terminal window: the message names the file that failed its checksum.
3. Press **P** for big text (for the projector). Press **?** to open the help once, so you know it is there.
4. Leave the menu switch on **Easy** for the class: photos, drawings, plain words, and a short explanation when you point at anything. No easy page needs scrolling on a laptop. When the examiner asks a technical question, press **D** (or click **Expert**): the same screen opens with tables, curves, timings, input fingerprints, code references and raw API JSON. The long expert screens are split into tabs (for example *Ablation study*: What each part adds · Where each part sits · All numbers · Final training · How the settings were chosen · Where it still fails), and each note starts short: click *More* for the full text. Press **D** again to go back.
5. Turn Wi-Fi off once and reload: the app still works, because nothing comes from the internet.
6. Keep `samples/stress_tests/` open in File Explorer for the unseen-file test.
7. Run `python -m pytest` once; it should end with `146 passed`.

## 30-second opening

> Universities usually notice a dropout too late. EduGuard AI reads the 36 fields a university already has after the first year and estimates whether the student will drop out, stay enrolled past the normal time, or graduate. Our model, SG-FusionNet, turns 8 groups of related fields into tokens, lets them interact through self-attention, mixes that with a small dense network through a learned gate, and is trained with a class-balanced focal loss for the minority Enrolled class. In the final training 15 teacher networks pass on what they learned to our one small network. Everything you will see is served live by one FastAPI process that loaded the five trained networks once, at start-up, and never trains anything.

## Easy demo for the class (about 6 minutes)

Use the Easy view. Point at things while you talk: a short explanation appears by itself.

| Time | Screen | Do | Say |
| --- | --- | --- | --- |
| 0:00 | **0 Home** | Show the photos. | "Some students leave university, some need more time, some graduate. Our AI looks at a student's record and says which of the three is most likely, so that teachers can help early." |
| 0:20 | **1 Check a student** | Click *Sara*. | "Sara passed no subjects. The AI says: may drop out, 79 % sure. The record is from a real student of the past, the name and face are invented. And the AI was right." |
| 0:45 | 1 | Under *What if…?* drag *Subjects passed, semester 2* to 7. | "What if Sara passes everything in semester 2? The AI changes its mind, but it says *Not sure*, only 51 %. Then a person should decide." |
| 1:10 | 1 | Drag *Subjects passed, semester 1* to 7. Point at *Why?* | "Now it says: will likely graduate, 85 %. Here are the three main reasons." |
| 1:40 | **2 Ask 5 AIs** | Click *Omar*. | "Five AIs vote. Three say Dropout, one Still studying, one Graduate. When only three agree, they were right about half of the time. When all five agree, 90 times out of 100." |
| 2:20 | **3 Check a class** | Click *Check the demo class*. Click the first student. | "A whole class in one click. Eight may drop out. The student who needs help most is at the top, and one click shows why." |
| 3:00 | **4 How good is it?** (open *Learn more*) | Point at the two lines. Choose *Students 84 to 166*, then click *TabNet* on the right. Then click *Right answers*, then *Fair score*. | "Each point is one student the AI never saw. The thick line is what really happened, the orange line is what our AI said; a red column is a mistake. Here our AI is right for 68 of 83, TabNet for 64. In one small group any AI can be lucky, so the line below the chart also gives all 664: ours 507, TabNet 485. It is right for 76 of 100 students it never saw, and for 86 of 100 when it says it is sure. Over five training runs ours is first in both scores. The lead in right answers is small, and we say so. Nobody reaches 100: some students leave for reasons that are not in the record." |
| 3:45 | **5 Parts of the AI** | Click *The connector*. | "Without attention the score falls by 1.3 points. That is small, so we call it a hint, not proof. On the right: 15 teacher AIs gave our AI extra lessons, and the score went up from 71.1 to 71.9." |
| 4:15 | **6 How it works** | Press *Play all steps*. | "Details, 8 groups, two readers, mix, answer. The numbers in steps 4 and 5 are live." |
| 5:00 | **7 Try to break it** | Press *Run all 24 tests*, then click *A photo, not a list*. | "Broken files and impossible numbers: it explains the problem and never crashes." |
| 5:40 | **8 Behind the scenes** | Press *Send a question*. | "The models are loaded once and only answer. Nothing is learning now." |

### If you are asked about the data, the features or the explanations (2 minutes)

The four pages are under *About the project* in the menu. Each one fits on one screen.

| Page | Do | Say |
| --- | --- | --- |
| **Overview** | Point at the 100 small people. | "Of 100 students, 32 left without finishing, 18 were still studying and 50 graduated. Below you see the whole project in five steps: the data, the features, the AI, the exam, the reasons." |
| **The data** | Point at the long bar. | "4,424 real students from Portugal. The AI learned from 3,096. With 664 we chose the settings. The last 664 were locked away for the final exam. Nothing is missing and no row is repeated. One weak point we found: 180 students of one course have no study record." |
| **The features** | Click *Semester 2*, then *Money*. | "36 details in 8 groups. Of the students who passed nothing in semester 2, 84 of 100 dropped out. Of those who passed six subjects, only 7. When the fees were not paid, 87 of 100 dropped out." |
| **Explainable AI** | Click *Sara*. Follow the bars from top to bottom. | "An average student has a 31 % chance to drop out. Sara passed nothing in semester 2: plus 55. And so on, until 79. The reasons add up to the answer. We also checked them: when we hide the three strongest groups, the chance falls by 37 points; with any three groups it is only 15." |

Press **D** on these pages to get the full tables: all 36 features with Cramér's V, SHAP and permutation importance, the 36 SHAP values of the student, and the five checks.

## Expert demo for the examiner (about 9 minutes)

Press **D** first, so the menu shows *Predict, Compare models, Batch CSV, ...*

| Time | Screen | Do | Say |
| --- | --- | --- | --- |
| 0:00 | **01 Predict** | Click the example chip *No units passed*. | "A real test student who passed 0 of 7 units in each semester. SG-FusionNet says Dropout (79 %), the Residual MLP from Lab 3 says Dropout (99 %). Both models received the same student." (F1, F2) |
| 0:30 | 01 Predict | In **What if?**, drag *Semester 2 → Units passed* from 0 to 7 (the average grade fills in at 12). | "The answer moves while I drag: each step is a live call without SHAP, about 20 ms; when I let go, the full answer with SHAP comes back. The Residual MLP jumps to Graduate (90 %), but SG-FusionNet says Enrolled with only 51 % and shows *Unsure: refer to an advisor*. One good semester after a failed one looks like a slow student, not a sure graduate." (F1, F3) |
| 1:15 | 01 Predict | Point at the coloured slider tracks, hover one. | "Each track is coloured by what our model would answer at that value, with everything else fixed: one batch call of about 100 what-if rows. You can see where the answer flips before you move anything." |
| 1:45 | 01 Predict | Drag *Semester 1 → Units passed* to 7. | "Now both say Graduate (85 % and 99 %)." Then point at **Why this answer?**: "the longest bars are the fields that moved this student's probability most, computed now, for this student." (F3) |
| 2:15 | 01 Predict | Click the **Borderline** chip. | "A perfect-looking record, but the fees are not paid. Both models say Dropout and both are wrong: this student was still enrolled. But SG-FusionNet is only 45 % sure and says *Unsure*; the Residual MLP is 65 % sure and gives no warning. Under each answer you see the exact margin, the 0.60 threshold (tuned on validation, not test), the forward-pass time and the input fingerprint that proves both models got the same tensor." (F2, F3) |
| 3:00 | **02 Compare** | Show the same student through all five models. | "One validation pass, one encoding pass, five models. Majority vote, probabilities and forward-pass time per model." (F2) |
| 3:45 | **03 Batch CSV** | Load *01 valid UCI semicolon*, then *Try a broken file → missing columns*. | "A whole file works; a bad file gets a clear message that names the missing columns, never a traceback." (F1, F5) |
| 4:45 | **04 Benchmarks** | On *Overview*, point at the actual-against-predicted chart and switch the model; then open *Confusion & metrics* and click a cell; then *ROC curves* → Enrolled. | "Actual against predicted for every test student; the counts of all five models are on the right and agree with the confusion matrices. Same 664 test students for all five models. We are best on Macro-F1, ROC-AUC, PR-AUC and Enrolled recall. In this single run the Residual MLP gets 3 more students right; over five seeds we are first on accuracy too." (F4) |
| 5:45 | 04 Benchmarks | Open the *Calibration* tab and move the threshold slider. | "At 0.60 we flag 28 % of students; accuracy on them is 51 % against 86 % on the rest. That is why the warning exists." |
| 6:30 | **05 Ablation** | Click variant B, then C. | "Removing attention costs the most Macro-F1. Removing the dense branch does not lower Macro-F1, but it costs Dropout recall. These runs use the Lab 4 training; the *Final training* tab shows what the final training adds, also for an MLP with the same help." |
| 7:15 | **06 Architecture** | Press **T** to trace a real student through the network, then click the *Gate* block. | "The strip above the diagram says how this student's answer was mixed, for example 30 % from the attention branch and 70 % from the dense branch." "Here are the live tensor shapes, the parameter count of every block and the exact file and line in the code." |
| 8:00 | **07 Stress test** | Press **Run all**. | "24 cases, 15 files and 9 API calls: every one gets the expected status code and a readable message; zero server errors, zero tracebacks." (F5) |
| 8:40 | **08 System** | Point to *loaded once* and *forbidden modules: none*. | "The weights were loaded once. No training module is imported by the server; that is checked at start-up." |

Keys: `0` start page, `1` to `8` jump between screens, `Ctrl+Enter` predicts, `D` easy / expert, `P` big text, `?` help.

## Unseen stress test playbook (defense step 2)

Screen names below are the Expert ones (press **D**).

| The examiner does | What happens | Where |
| --- | --- | --- |
| Types an outlier (age 95, 45 units, grade 199) | 200 with warnings ("outside the training range", "inconsistent") next to the prediction; the prediction is still shown, with a caution. | 01 Predict, 07 Outlier builder |
| Types an impossible value (age 120, Debtor 3, text in a number) | 422: an alert names the field and the reason, the field turns red under *All 36 fields* (the tab gets a red dot), and the last good prediction stays visible but greyed. Several bad fields are reported together. | 01 Predict |
| Uploads a photo renamed to .csv | 415 `not_csv`: "This file is a PNG image, not a CSV text file. Export the sheet as CSV (UTF-8) and try again." | 03 Batch, 07 Stress |
| Uploads an Excel file | 415 `unsupported_file_type` with the hint *File > Save As > CSV UTF-8*. | 03 Batch |
| Uploads an empty file or only a header | 400 `empty_file` / `no_rows`. | 03 Batch |
| Deletes columns from a valid CSV | 422 `missing_fields`, listing each missing column (with a "did you mean" when the name is close). | 03 Batch |
| Uploads a file with broken bytes | 400 `corrupted_file`. | 03 Batch |
| Switches baseline / proposed on the same input | *Model* and *Compare with* selectors on 01 Predict, or the model switches on 02 Compare; the input fingerprint proves identical input. | 01, 02 |
| Gives a file of their own | Drop it on the *Bring your own file* zone in 07 Stress test or on 03 Batch; nothing on the server needs to change. | 07 |

All 15 prepared files and their expected answers are listed in `samples/stress_tests/README.md`; `tests/test_api.py` checks them automatically.

## Live code and weight audit (defense step 3)

Screen 06 shows this table live from `GET /audit` in the Expert view (press **D**); the line numbers below were generated from the same function (`src/inference.py: code_map`).

| Area | What to show | File : lines | Symbol |
| --- | --- | --- | --- |
| Model | Study-progress step (ratios from the encoded row) | `src/proposed_model.py:222-241` | `StudyProgress` |
| Model | Semantic group tokenizer | `src/proposed_model.py:244-260` | `GroupTokenizer` |
| Model | Multi-head self-attention | `src/proposed_model.py:263-282` | `MultiHeadSelfAttention` |
| Model | Transformer block (pre-LayerNorm) | `src/proposed_model.py:285-309` | `TransformerBlock` |
| Model | Residual dense branch | `src/proposed_model.py:312-331` | `ResidualDenseBranch` |
| Model | Gated fusion | `src/proposed_model.py:334-343` | `GatedFusion` |
| Model | SG-FusionNet forward pass | `src/proposed_model.py:382-407` | `SGFusionNet.forward` |
| Model | Ablation switches (variants A-E) | `src/proposed_model.py:119-150` | `VARIANTS` |
| Loss | Class-balanced focal loss | `src/losses.py:18-37` | `ClassBalancedFocalLoss` |
| Loss | Class-balanced weights (Cui et al.) | `src/losses.py:9-15` | `class_balanced_weights` |
| Training | Final training loop: averaged weights + early stopping | `src/self_distillation.py:80-132` | `fit` |
| Training | Teacher networks (each judges students it never saw) | `src/self_distillation.py:147-154` | `train_teacher` |
| Training | Final network learns from labels and teachers | `src/self_distillation.py:165-182` | `train_student` |
| Training | Lab 4 training loop (ablation study) | `src/train_proposed.py:93-174` | `train_model` |
| Preprocessing | Preprocessor fitted on the train split | `src/data_pipeline.py:153-212` | `prepare` |
| Preprocessing | Same preprocessor applied at inference | `src/inference.py:374-376` | `SharedArtifacts.encode` |
| Preprocessing | Parity check: checkpoint vs served preprocessor | `src/inference.py:416-432` | `_NetworkPredictor._setup` |
| Weights | SHA-256 check of preprocessors | `src/inference.py:289-324` | `SharedArtifacts.__init__` |
| Weights | Load proposed checkpoint | `src/proposed_model.py:473-480` | `load_proposed_checkpoint` |
| Weights | Load + verify a baseline checkpoint | `src/inference.py:683-704` | `BaselinePredictor.__init__` |
| Weights | All five models loaded once | `src/inference.py:711-725` | `ModelRegistry.__init__` |
| Explainability | SHAP for each prediction (Expected Gradients, fixed path grid) | `src/explainability.py:52-88` | `expected_gradients` |
| Explainability | Raw-field SHAP: one-hot columns summed per field | `src/numpy_runtime.py:101-103` | `aggregate_to_raw` |
| Explainability | Attention rollout | `src/proposed_model.py:410-422` | `attention_rollout` |
| Deployment | Engine choice: PyTorch or NumPy | `src/inference.py:80-88` | `default_backend` |
| Deployment | Checkpoint reader without PyTorch | `src/numpy_runtime.py:190-210` | `read_checkpoint` |
| Deployment | Preprocessor without scikit-learn | `src/numpy_runtime.py:253-325` | `NumpyPreprocessor` |
| Deployment | Input gradients for SHAP without PyTorch | `src/numpy_runtime.py:542-725` | `Tape` |
| Validation | Field rules (hard errors) | `src/input_validation.py:64-90` | `field_rules` |
| Validation | Training-range and consistency warnings | `src/input_validation.py:327-382` | `RecordValidator.check_values` |
| Validation | CSV upload parsing | `src/input_validation.py:171-232` | `parse_csv_bytes` |
| Web app | Start-up: registry built once | `app/main.py:101-127` | `lifespan` |
| Web app | POST /predict | `app/main.py:384-390` | `predict` |
| Web app | POST /compare | `app/main.py:394-400` | `compare` |
| Web app | Error handlers (no tracebacks) | `app/main.py:206-211` | `unhandled_error` |

What to say for each:

- **Model blocks:** `GroupTokenizer` makes one token per semantic group; `TransformerBlock` is pre-LayerNorm MHSA + FFN; `ResidualDenseBranch` is the global view; `GatedFusion` is `g * attention + (1 - g) * dense`.
- **Loss:** `ClassBalancedFocalLoss` weights each class by `(1 - β) / (1 - β^n_c)` (Cui et al.) and multiplies the cross-entropy by `(1 - p_t)^γ` (Lin et al.); β = 0.999, γ = 1.
- **Final training:** `teacher_jobs` cuts the training students into five parts, three times; `train_teacher` trains on four parts and judges the fifth; `train_student` mixes the true label and the average opinion half and half. `fit` keeps a running average of the weights. Validation picks the epoch; the test split is never read in this file.
- **Preprocessing parity:** the server encodes with the same `preprocessor.pkl` the models were trained with. Each checkpoint stores that file's SHA-256, and `_NetworkPredictor._setup` refuses to serve a checkpoint trained with a different one. `tests/test_inference.py` shows the web path reproduces the offline test probabilities.
- **Weight loading:** `ModelRegistry.__init__` runs once inside `lifespan()`; every file is checked against `weights_manifest.json` before `torch.load(..., weights_only=True)`. `/health` shows `load_count = 1`.
- **Deployment:** the live website on Vercel cannot hold PyTorch (5.4 GB against a 500 MB limit), so it runs the same weight files through `src/numpy_runtime.py`. `default_backend` picks the engine; `read_checkpoint` reads the `.pt` files without PyTorch and refuses anything that is not a tensor or a plain value; `Tape` computes the input gradients SHAP needs. On all 664 test students it predicts the same class as PyTorch.

## Numbers to remember

| Item | Value |
| --- | --- |
| Data | UCI 697, 4,424 students, 36 raw fields → 129 encoded; split 3,096 / 664 / 664 (seed 42), no overlap |
| Outcomes | 1,421 Dropout / 794 Enrolled / 2,209 Graduate (32 / 18 / 50 of 100) |
| Strongest features (Cramér's V) | units passed semester 2 0.53, semester 1 0.48; grade semester 2 0.45; fees paid 0.43 |
| SHAP per group (mean, in points) | semester 2 19, semester 1 8, money 7, joining 5, family 4, country 3, student 2, earlier school 2 |
| Checks of SHAP (664 test students) | adds up within 1.1 points; hide the top 3 groups −36.9 points, random 3 −15.0; same top reason with a second sample 95.9 % |
| Parameters | SG-FusionNet 53,059; MLP 75,523; Residual MLP 215,811; 1D-CNN 48,131; TabNet 36,008 |
| Cross-validation, 3,760 students | ours 0.719 Macro-F1 / 0.771 accuracy (Lab 4 training 0.711 / 0.763); MLP 0.703 / 0.767; Residual MLP 0.702 / 0.768; MLP with the same extra training 0.710 / 0.776 |
| Test Macro-F1 (seed 42) | ours 0.713 (Lab 4 training 0.705); Residual MLP 0.701; MLP 0.697; 1D-CNN 0.665; TabNet 0.623 |
| Test accuracy (seed 42) | ours 0.764; Residual MLP 0.768; MLP 0.758 |
| 5-seed mean, test | Macro-F1: ours 0.723 ± 0.007; MLP 0.707 ± 0.012; Residual MLP 0.696 ± 0.016. Accuracy: ours 0.767; MLP 0.765; Residual MLP 0.761 |
| Bootstrap P(ours better), single seed | vs Residual MLP 0.78, vs MLP 0.86 (not significant); vs 1D-CNN 0.99, vs TabNet 1.00 |
| ROC-AUC / PR-AUC | 0.895 / 0.783 (best of five) |
| Enrolled recall | 0.555 (66 of 119), Residual MLP 0.429 (51 of 119) |
| Calibration (ECE) | ours 0.070; MLP 0.129; Residual MLP 0.077; 1D-CNN 0.109; TabNet 0.024 |
| Low-confidence flag (0.60, tuned on validation) | test: 28.2 % flagged, accuracy 50.8 % flagged vs 86.4 % confident |
| Ablation (5 seeds, Lab 4 training) | B attention −0.013 Macro-F1 (4/5); C dense branch −0.050 Dropout recall (4/5); D focal loss −0.055 Enrolled recall (4/5); E grouping −0.024 Dropout recall (4/5) |
| Serving (laptop CPU) | 18 ms per prediction round trip; 0.29 s with SHAP; five models 20 ms; 664-row CSV × 5 models ≈ 0.5 s; start-up ≈ 3 s |
| Tests | 146 pytest tests (55 of them check the NumPy engine against PyTorch); 15 stress files + 9 API stress cases |

## Viva questions (two per member; practise all of them)

**Model**

1. *Why one token per group instead of one per feature (FT-Transformer)?* Related columns describe one concept (the 6 curricular-unit fields of a semester, all one-hot columns of a field). 8 tokens instead of 36 make attention cheaper (9×9 maps) and readable: we can say "semester 2 attended to finance".
2. *What does the gate learn?* For each of the 32 channels a value g between 0 and 1 from both summaries; h = g·attention + (1 − g)·dense. Screen 06 shows the live gate values for a student.
3. *Why focal loss with class-balanced weights?* Enrolled is 18 % of students. The class weights raise its share of the loss; the focal term down-weights easy, already-correct students. Ablation D shows Enrolled recall falls by 0.055 without it.
4. *What does the CLS token do?* It is a learnable vector placed before the 8 group tokens; attention lets it gather information from every group, and its final state is the attention branch's summary [B, 32].

**Evaluation**

- *What is self-distillation?* Fifteen networks of the same design each judge students they never saw. Their average opinion, for example "50 % Enrolled, 45 % Graduate", teaches the final network more than the bare label does, and one unlucky label does less harm.
- *Is it unfair that only your model got extra training?* We checked: an MLP with the same three extras reaches 0.776 accuracy, a little above ours (0.771), but its Macro-F1 is lower (0.710 against 0.719) because it finds fewer Enrolled students. The table is on the Ablation screen.
- *Why not 100 %?* No network we tried got past 78 %; gradient boosting stops at 79 %. Failure case 2 passed all 15 units with good grades and still left. The reason is not in the 36 fields.
- *Why not XGBoost or random forest?* The course is about neural networks, so those are our five models. We did check gradient boosting on the same cross-validation folds: 0.786 accuracy and 0.720 Macro-F1, with balanced classes 0.771 and 0.723. That is as good as ours or slightly better; trees are strong on small tables. We say "best of our five networks", never "best of all methods". SG-FusionNet adds attention per group, a gate and a calibrated warning.

5. *Is the improvement significant?* Not on one seed against the MLP and Residual MLP (bootstrap P = 0.86 and 0.78). Over five seeds our mean Macro-F1 is the highest (0.723 ± 0.007). We report both.
6. *Why Macro-F1 and not accuracy?* Accuracy rewards ignoring the Enrolled class; Macro-F1 weighs the three classes equally.
7. *How did you choose 0.60?* On the validation split: below it, validation accuracy drops sharply (56 % flagged vs 86 % confident). The test split was never used to choose anything.
8. *Which ablation surprised you?* Removing the dense branch (C) did not lower Macro-F1; it lowered Dropout recall and raised Enrolled recall, so it shifts errors. We kept it because missing a dropout is the costliest error.

**Web app**

9. *How do you know the weights are loaded only once?* `ModelRegistry()` is created in FastAPI's `lifespan()`; `/health` reports `load_count = 1` and the load time; a test asserts it after several requests.
10. *How do you prove there is no training code in the app?* `tests/test_api.py` parses every file in `app/` and fails on optimizer, `.backward()`, `.step()` or training imports; at start-up the server checks `sys.modules` for training modules and shows the result on `/health`.
11. *What happens with a wrong file?* The parser checks size, type (magic bytes), encoding, separator, header, duplicates and rows before any model runs, and returns one JSON error envelope that the page shows as an alert.
12. *How do the baseline and proposed get the same input?* `/compare` validates and encodes the record once and feeds the same tensor to each model; the response carries one fingerprint for all.

**Explainability and data**

13. *How is SHAP computed?* Expected Gradients: integrate gradients from 100 training rows to the student along 16 points each, then sum the one-hot columns of each raw field. The base value plus the contributions equals the model's probability.
    - *How do you know the explanations are right?* We tested them on all 664 test students. They add up to the model's answer (largest gap 1.1 points). Hiding the three strongest groups lowers the answer by 36.9 points, three random groups only 15.0. A second background sample names the same strongest group for 95.9 % of the students, and permutation importance finds the same top three groups.
    - *Why is the rank correlation with permutation importance only 0.61?* The two methods ask different questions. Units passed in semester 1 and 2 go together (Spearman 0.89), so shuffling one of them changes little because the other still carries the information. SHAP shares the credit between them. On the strong features both agree.
    - *Where does the data come from?* The Polytechnic Institute of Portalegre in Portugal, students who started between 2008/09 and 2018/19; UCI dataset 697, licence CC BY 4.0.
    - *What exactly is a dropout here?* The result was written down when the normal time of the course was over. A student who moved to another course or university also counts as a dropout.
    - *Is the dataset clean?* Yes: no empty cell, no repeated row, nobody passed more units than they took. One weak point: 180 students of *Animation and Multimedia Design* have only zeros in their study fields.
    - *The classes are unbalanced. What did you do?* The split keeps the same mix in every part (stratified), the loss gives small classes more weight, and we report Macro-F1.
14. *Do SHAP values show causes?* No. They show what the network relies on. Correlated fields share credit.
15. *Could the model be unfair?* We have not audited it across gender, age or nationality; that is listed as a limitation.
16. *What are the most common errors?* Graduates called Enrolled (39) and dropouts called Enrolled (36); the five most confident errors depend on facts outside the 36 fields (later semesters, payment dates, personal reasons).

## Git commit audit

Marks scale with authorship, so each member should commit their own part under their own Git identity (`git config user.name` / `user.email`) before tagging `v3.0-terminal`. A split that matches the code:

| Member | Owns | Suggested commits |
| --- | --- | --- |
| A | serving backend | `app/main.py`, `app/run.py`, `src/inference.py` (registry, audit), `src/input_validation.py`, `tests/` |
| B | web frontend | `app/static/` (design system, charts, the start page, the eight screens in an easy and an expert version, the four *About the project* pages, hover help), `docs/figures/system_architecture.svg`, screenshots |
| C | evidence and documents | `src/export_dashboard.py`, `src/dataset_analysis.py`, `src/make_stress_samples.py`, `samples/`, `README.md`, `Final_Project_Report.*`, this guide |

Commit in small steps with messages that say what changed (for example `serve: build ModelRegistry once in lifespan`, `ui: compare screen with five-model agreement`). See `docs/RELEASE_v3.0-terminal.md` for the tag commands.

## If something goes wrong

| Problem | Fix |
| --- | --- |
| Port 8000 busy | `run_app.bat` picks the next free port automatically and prints it. |
| Browser shows an old page | `Ctrl+Shift+R` (the server sends no-cache headers, so this is rare). |
| "Models unavailable" banner | Read the terminal message: a checksum or missing file. Restore `saved_models/` from Git. |
| Projector too small | Press `P` for big text, or `Ctrl` + `+`. |
