# MLModelAdvisor — Hybrid Expert System

Dataset-aware algorithm recommendation for **classification, regression, clustering and anomaly detection**.

This is an offline, prediction-only extension of the original project:
[ashtjaouad/MLModelAvisor-MetaDB-ANN](https://github.com/ashtjaouad/MLModelAvisor-MetaDB-ANN).
The original snapshot tree is `0da26481fd1a643dd3b1dae258d36d0f123176d0`.
The original notebooks, saved ANN weights and legacy feedback implementation are retained. This archive contains **no benchmark datasets, raw user datasets, SQLite databases or dataset caches**. Empty folders indicate where to restore your own files.

## 1. Architecture

```text
User task + CSV (automatic) or explicit manual facts
                     |
     +---------------+----------------+
     |                                |
  Facts / profile                Exact ANN meta-features
     |                                |
  40-rule knowledge base         Existing ANN1–ANN4 weights
  deterministic inference        original saved preprocessing
     |                                |
  Symbolic scores + traces       ANN prediction scores
     +---------------+----------------+
                     |
             optional rank fusion
                     |
           ranked candidates + reasons
                     |
         consent-based feedback staging
             (ratings kept separate)
                     |
          actual comparable measurements
           + explicit human review
                     |
            existing task SQLite MetaDB
                     |
         export / later validated retraining
```

The symbolic expert system is rule-based, not trained from examples. It handles dataset structure, compute constraints, known relationships, cluster geometry, anomaly patterns, and interpretability. Each fired rule has an identifier, conditions, score delta and reason. It refuses invalid inputs, respects explicit exclusions, explains preprocessing, and reports tied recommendations. Its inference engine evaluates production rules once against the explicit facts; it does not claim multi-step inference.

| ANN | Task | Number of candidates | Exact meta-features | Ground-truth metric |
|---|---|---:|---:|---|
| ANN1 | Regression | 5 | 12 | RMSE (minimize) |
| ANN2 | Clustering | 5 | 3 | ARI (maximize) |
| ANN3 | Classification | 6 | 7 | Accuracy (maximize) |
| ANN4 | Anomaly detection | 4 | 37 | Average precision (maximize) |

## 2. Run locally (Mac / Linux / Windows)

Python 3.12 was used for testing. Prediction uses only CPU-compatible Python packages; no TensorFlow, GPU or ANN retraining is necessary. The Python 3.12 test version is **not** a hard requirement in the new requirements file; supported versions depend on the installed dependencies.

In the extracted project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 advisor.py --help
python3 -m unittest discover -s tests -v
```

On Windows use `py -m venv .venv` and `.venv\Scripts\activate`, then `python` after activation.

**No local Python installation?** Open `Run_Hybrid_Colab.ipynb` in Google Colab. It contains a setup cell, a no-data symbolic demonstration, optional CSV prediction, and a feedback example. Upload this ZIP to your Google Drive first and edit the ZIP path in the notebook.

## 3. Recommendations

### Manual mode (no CSV needed)

```bash
python3 advisor.py recommend --task classification --manual
```

Enter sample count, predictor count, numeric/missing fractions, class count, approximate minority ratio, known relationship, compute budget and interpretability preference. Leave unknown optional fields blank. The default manual mode is symbolic because these facts do not contain every ANN meta-feature.

### Automatic mode (your real CSV)

```bash
python3 advisor.py recommend --task classification --csv "/path/to/dataset.csv" --target target --mode hybrid
python3 advisor.py recommend --task regression --csv "/path/to/regression.csv" --target price --mode hybrid
python3 advisor.py recommend --task clustering --csv "/path/to/clusters.csv" --label class --k 3
python3 advisor.py recommend --task anomaly --csv "/path/to/anomaly.csv" --label is_anomaly
```

Select the learning task explicitly. For supervised tasks, specify the target column. For unsupervised tasks, specify any ground-truth label column to exclude it from predictors; omit `--label` if the dataset truly has no such column. Clustering requires the desired number of clusters. ANN1 and ANN4 require prepared numeric data; ANN4 requires at least 30 observations. The advisor does not silently encode/impute input datasets.

### Modes and controls

- `--mode symbolic`: explainable rules only; works without saved ANN models or training data.
- `--mode ann`: original ANN only (subject to input validity and explicit algorithm exclusions).
- `--mode hybrid`: rank fusion; default for CSV. If the ANN cannot run, falls back to symbolic with an explicit explanation; use `--strict-ann` to refuse fallback.
- `--weight 0.35`: symbolic fraction in hybrid (35% rules, 65% ANN by default). The score is weighted normalized Borda ranking, NOT a measured probability, accuracy or performance metric. Adjust and validate the weight on independent datasets before reporting it scientifically.
- `--relationship nonlinear`, `--geometry nonconvex`, `--anomaly-pattern local`, `--budget tight`, `--interpretable`: domain preferences, when known.
- `--exclude "RBF SVM"`: exclude candidates (repeat as needed).
- `--json` or `--output result.json`: full scores, facts, rule traces and warnings. Existing output files are not overwritten.
- `python3 advisor.py contract classification`: exact original ANN meta-feature and candidate order.

## 4. Feedback: convert a new dataset into MetaDB and add it to the old one

The new feedback workflow is deliberately separate from model inference and retraining. A rating of 5 or "yes, suitable" **is not** a ground-truth accuracy/RMSE/ARI/AP label. The model's predicted scores are never used as its future training targets.

### Step A — Restore the old database (one time)

If you already have the original SQLite files, put them in `database/ann1.sqlite` through `database/ann4.sqlite`. The new converter checks the original tables and contracts. You can also choose an alternate existing database with `--db path/to/ann3.sqlite`.

If you only have the original training CSV files, restore them in the folders below, then initialize the task you need:

```bash
python3 feedback.py import-old --task classification
python3 feedback.py import-old --task clustering
python3 feedback.py import-old --task regression --regression-dir data/regression_aug
python3 feedback.py import-old --task anomaly
```

The import reads the source table without modifying it. ANN1 needs the original regression raw files to compute its 12 meta-features; missing files are marked as missing metadata, never fabricated. Existing databases should be backed up before merging. You generally **do not** need to re-import if the old SQLite database already exists.

### Step B — Collect a new dataset

Option 1: Ask the end user after obtaining their recommendation:

```bash
python3 advisor.py recommend --task classification --csv new_dataset.csv --target target --ask-feedback --family new_family
```

The user can decline metadata retention. If they consent, they can enter a rating from 1–5. The program prints a submission ID.

Option 2: Explicitly convert a new dataset and obtain a recommendation:

```bash
python3 feedback.py collect --task classification --csv new_dataset.csv --target target --consent --family new_family
```

Both methods write only meta-features, a SHA-256 fingerprint, candidate recommendations, family identifier and optional feedback to `database/hybrid_feedback.sqlite`. Raw records and raw CSV are never copied there. Use the same family ID for related variants to support grouped train/test splits. Keep consent and data governance in mind; derived meta-features, feedback text and group identifiers may still reveal information.

### Step C — User evaluates the actual algorithms

```bash
python3 feedback.py list
python3 advisor.py contract classification
```

Obtain measured scores from real evaluations, with the **same data, appropriate splits, metric, preprocessing, implementation and documented seed/hyperparameters** for all candidates. Do not compare a C4.5 label against a different CART classifier, or report an accuracy as AP or ARI. C4.5, GAM and XGBoost are not automatically replaced with scikit-learn alternatives.

The following is **syntax only** (replace every placeholder with a real measured result; no invented scores):

```bash
python3 feedback.py record SUBMISSION_ID --rating 4 \
  --score "Random Forest=MEASURED_VALUE" \
  --score "KNN=MEASURED_VALUE" \
  --protocol "Describe identical evaluation protocol, data split, metric, seed, preprocessing, implementation and versions"
```

Add the remaining candidate results using the same exact protocol string. Partial results and ratings can be stored but cannot be merged as full training cases. For promoted training cases, all five/six/four candidates for the corresponding task must have measured scores. Accuracy and AP must be in [0,1], ARI in [-1,1], RMSE nonnegative.

For clustering and anomaly detection, ARI/AP need independent reference labels. If unavailable, keep subjective feedback in staging; do not invent labels or scores. A real evaluation and human verification are required, rather than automatic benchmarking of arbitrary input.

### Step D — Human review and append to the existing MetaDB

```bash
python3 feedback.py merge SUBMISSION_ID --reviewed
```

This checks the feature and algorithm contract, verifies complete score coverage and a recorded protocol, and transactionally appends one dataset and its measured scores to the same legacy `datasets` and `scores_initiaux` tables. The new `hybrid_provenance` table records the fingerprint, protocol and review time. Repeating the same merge is idempotent. A conflicting result is rejected. The original database's previous rows and source CSV are preserved.

The `--reviewed` flag is the researcher's attestation: the program validates the format and consistency, but cannot independently verify whether externally provided measurements are truthful, equivalent to the old benchmark protocol or scientifically sound.

### Step E — Export combined old + new MetaDB

```bash
python3 feedback.py export --task classification --output classification_metadb_merged.csv
```

The export has one row per dataset with the exact ANN input features, one measured-score column per algorithm, split group and a `training_ready` flag. It is a **canonical wide-format MetaDB**; it is not a byte-compatible replacement for the original long-format CSV notebooks. The existing SQLite schema is the primary integration point.

### Step F — Retraining is a later, explicit decision

The new advisor does **not** silently update the original ANN weights or claim an improvement. Use an independent, dataset-family-grouped validation set and compare old ANN, symbolic and hybrid performance. The existing legacy feedback trainer lives under `mladvisor_feedback/`. To use those tools, restore/import data into `mladvisor_feedback/db/annX.sqlite` explicitly (use `--db` for both import and merge), install its own requirements and run its retraining commands after reviewing the data. Its models are separate; it does not replace the root saved ANN models used by the hybrid advisor. Legacy retraining can count merged examples among initial scores; manual retraining may be needed; no automatic promotion to the root ANN. See its original README.

## 5. Restore your datasets

The folders exist but are intentionally empty:

```text
data/Classification/classification_evaluation.csv
data/Clustering/clustering_evaluation.csv
data/Regression/advisor_training_table_regression_aug.csv
data/anomaly/meta_adbench_4algos.csv
data/regression_aug/*.csv
database/ann1.sqlite through ann4.sqlite
notebook/donnees/*.npz
```

Restore any original ANN4 cache if needed by its training notebook; the new inference path does not use it. The original notebooks may retain saved outputs from previous runs and hardcoded paths that need adapting to your environment. The prediction-only extension does not rely on the source CSVs or databases.

## 6. Source and files

- `advisor.py`: integrated recommendation CLI.
- `feedback.py`: collect, record, import, merge, export and inspect feedback.
- `symbolic_expert_system/knowledge_base.json`: 40 editable rules.
- `symbolic_expert_system/engine.py`: inference; `profile.py`: manual/automatic facts.
- `symbolic_expert_system/ann_features.py`: four original ANN feature contracts.
- `symbolic_expert_system/ann_adapter.py`: saved weights + original transforms, NumPy inference.
- `symbolic_expert_system/advisor.py`: reasoning, prediction and fusion orchestration.
- `symbolic_expert_system/feedback.py`: consent, MetaDB conversion and guarded merging.
- `models/ANN1–ANN4/`, `notebook/ANN1–ANN4.ipynb`: original trained assets and training notebooks.
- `tests/`: automated integration tests; `TEST_RESULTS.md`: validation scope.
- `Run_Hybrid_Colab.ipynb`: online setup.
- `IMPLEMENTATION_REPORT.md`: design and limitations.

## 7. Compatibility and safety

The original ANN saved root models were tested in the current CPU environment. Some original scikit-learn scaler pickles were created with version 1.10.0 and produced version warnings under 1.8.0. Use the creator's environment for strict reproducibility. The two optional original extras (`landmarking.joblib`, `anomaly_detection_advisor.joblib`) were retained unchanged but are not used in the new adapter; they could not be deserialized in this test environment. Only deserialize known, trusted project model bundles: joblib/pickle can execute code.

Rules and fusion weights are design choices, not yet statistically calibrated. The original notebooks and legacy trainer were not rerun on full datasets. The actual benchmark accuracy and whether feedback improves the ANN remain to be evaluated.
