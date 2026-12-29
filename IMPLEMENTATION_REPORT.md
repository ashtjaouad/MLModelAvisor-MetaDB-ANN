# Implementation report — MLModelAdvisor Hybrid

## Context and design objective

The existing repository recommends algorithms through four trained ANNs. The added symbolic part supplies reasoning based on explicit domain knowledge, transparent constraints, and explainable decisions. A separate feedback pipeline lets the tool collect compatible meta-features and later add validated measured algorithm performance to the original MetaDB.

The design preserves the colleague's saved models and notebooks, adds new functionality independently, and avoids retraining or requiring a GPU.

## Symbolic expert-system components

| Component | Responsibility | Rationale |
|---|---|---|
| Fact base | Dataset structural facts and stated preferences | Unknown information remains unknown, instead of invented values |
| Knowledge base | 40 JSON production rules across four task types | Editable and auditable without changing Python logic |
| Inference engine | Evaluate conditions, apply signed points, explicit constraints | Deterministic explanation with rule IDs and reasons |
| Explanation | Candidate descriptions, fired-rule traces and preparation advice | Helps the user understand trade-offs and limitations |
| ANN adapter | Four saved ANN contracts, original learned weights and scaling | Existing research and trained assets retained |
| Rank fusion | Tie-aware rank normalization, configurable weight | Symbolic points and ANN scores have different units; avoid averaging unlike scales |

The candidate catalog follows the original ANN output order, covering 20 task-specific candidate entries. These include some common algorithm families repeated across tasks. The ANN1/ANN4 meta-features include landmark calculations; ANN2/ANN3 use dataset metadata. The ANN inference wrapper reconstructs the original Dense forward pass from saved Keras/joblib weights rather than retraining or substituting a new model. It does not run the original classification landmarking add-on in place of ANN3.

The hybrid decision maps both symbolic and ANN scores to tie-aware normalized ranks, combines those scores with 0.35 symbolic + 0.65 ANN by default, and sorts. First-place ties are identified. The ranking weight is a heuristic to be calibrated, not empirical proof of superiority.

## Feedback data lifecycle

1. User supplies a raw dataset and selects task/target/reference label.
2. User explicitly consents to metadata retention. Raw rows are not copied; a SHA-256 digest identifies identical files within a task.
3. The converter uses the original ANN feature contract. It stores a recommendation and optional satisfaction note, distinct from ground-truth results.
4. The user supplies measured results for actual algorithm implementations, all from one described comparable evaluation protocol.
5. Score ranges, algorithm names, exact feature names, complete candidate coverage, duplicate/conflicting scores and protocol consistency are checked.
6. After review, a transaction appends the new dataset and its scores to the existing compatible SQLite MetaDB. Existing IDs are not silently overwritten. Separate provenance identifies the feedback entry.
7. Export produces a canonical wide merged table for later training, with an explicit training-readiness marker. Original CSVs are read-only. Missing ANN1 historical metadata is not guessed.
8. Future research may evaluate whether new verified examples improve models. There is no automatic retraining or promotion of model artifacts.

A numeric rating is useful for user satisfaction but scientifically insufficient to establish which algorithm really performs best. Storing predictions or votes as ground truth would create self-confirmation bias. Complete measured comparisons and explicit review reduce this risk. The pipeline cannot independently certify metrics entered by a human, detect the same dataset after arbitrary reformatting, or guarantee matching old benchmark implementation details. Assign shared family identifiers to related datasets; protect against leakage across families.

## Suggested experimental evaluation (future work)

Use held-out dataset families not involved in training or rule tuning. Compare symbolic alone, original ANN, hybrid, and an explicitly defined baseline. Measure Top-1, Top-3, NDCG@3 and performance regret with the appropriate metric for each task; report computation time and uncertainty. Calibrate fusion weights exclusively on development families. Compare pre/post-feedback performance on an untouched test set. Do not claim gains before measuring them.

## Integration decisions and limitations

- Prediction-only runtime does not need TensorFlow; legacy retraining may require it.
- Original notebooks and models are preserved, but actual training requires the user's benchmark data and notebook path adjustments.
- Current saved scalers may raise a version compatibility warning. Optional extra model artifacts are not used by the hybrid wrapper.
- The feedback staging database is separate from original datasets, and the output package contains neither. Merge targets can be chosen explicitly.
- The legacy module is preserved; new merging writes to the same compatible schema but does not activate a new root ANN. The CSV export is a new wide schema, not a drop-in substitute for the original notebook CSV.
- No performance claims are made from synthetic test fixtures. Unit and integration tests validate behavior; research accuracy requires real datasets.
