# Validation report

The final integration was tested on Python 3.12 (CPU), NumPy 2.3.5 and scikit-learn 1.8.0 with h5py installed.

## Automated tests

`python -m unittest discover -s tests -v`: **24 tests passed**.

- Four original saved ANN model contracts and numerical inference.
- Four task-specific symbolic profiles, rule parsing, rule traces, constraints, tie handling, hybrid rank weights, explicit fallback.
- Target/reference-label exclusion and invalid input guards.
- Feedback consent, rating separation, duplicated input detection, required measured scores, consistent protocols, score range validation.
- Complete feedback merge and export for each of the four task types, repeated merge idempotency, and preservation of the original database records.
- Original-schema imports for all four task types and incomplete ANN1 meta-features.

CLI smoke tests: interactive manual classification, automatic classification with consent and rating, feedback list, and CLI help.

## Original-source compatibility

The GitHub tree was verified against `0da26481fd1a643dd3b1dae258d36d0f123176d0`. All 35 retained original source/notebook/model/metadata files were verified byte-for-byte by Git blob hash. Original training CSV imports succeeded in private temporary copies; the 652 ANN1 historical rows lacked raw regression files in the test and were marked missing meta-features. The actual original SQLite database contracts were inspected, then each merge tested on a disposable copy.

| Task | Imported original rows | Result of one disposable-copy merge |
|---|---:|---:|
| Regression | 652 (meta-features incomplete without original raw data) | 652 → 653 |
| Clustering | 228 | 228 → 229 |
| Classification | 105 | 105 → 106 |
| Anomaly | 141 | 141 → 142 |

These tests use temporary generated inputs and arbitrary QA-only score fixtures, not experimental performance measurements. No QA data or database copy is included.

## Saved model parity

The original Dense forward pass was independently compared with Keras 3.16.0 using its NumPy backend on 20 generated preprocessed vectors per member. All 12 original ensemble/model members (3 regression, 1 clustering, 5 classification, 3 anomaly) matched exactly in this environment (maximum absolute error 0.0). This validates the numeric implementation at the tested inputs, not statistical accuracy or full end-to-end equivalence under all environments. TensorFlow was not tested.

Several saved scaler artifacts warn that the creator used scikit-learn 1.10.0 rather than the tested 1.8.0. The root primary models ran; two optional original extra pickle files were retained but not used because they did not load in this environment. Match the original training environment when reproducing scientific experiments.

## Not yet validated

Original notebook training runs, the legacy feedback trainer's actual retraining, benchmark generalization, scientific calibration of the symbolic rule weights or hybrid fusion weight, and real external feedback measurements. Colab notebook source is provided for the user's environment; it was not run in a live Colab session.
