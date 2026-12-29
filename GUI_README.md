# MLModelAdvisor — Graphical interface add-on

This add-on is designed for the already installed `MLModelAdvisor_Hybrid` project. It uses your original trained models and SQLite databases through the existing Python APIs. It does not replace project data, core scripts, notebooks or trained weights.

## Install on macOS

Unzip the add-on at the root of the installed project. In Terminal:

```bash
unzip -n "$HOME/Downloads/MLModelAdvisor_GUI_Addon.zip" -d "$HOME/Desktop/MLModelAdvisor_Hybrid"
cd "$HOME/Desktop/MLModelAdvisor_Hybrid"
python3 gui.py
```

If the file is elsewhere, adjust its path. The browser opens at `http://127.0.0.1:8765`. If it does not open automatically, enter that URL manually. Keep the Terminal running while using the GUI. Press Ctrl+C to stop it. If the port is busy, use `python3 gui.py --port 8766`.

No extra Python libraries, internet connection, TensorFlow, Node installation or server deployment are needed beyond the original project's installed requirements.

## Screens

1. **Algorithm advisor:** Select classification, regression, clustering or anomaly detection. Upload a UTF-8 CSV with a header (up to 25 MB), select the target/reference label, and specify k for clustering. Alternatively choose Manual profile for symbolic recommendations. The Try manual example button runs an illustrative input. CSV mode supports ANN-only, symbolic and hybrid. The hybrid weight slider changes the symbolic contribution. Advanced preferences include geometry/relationship/pattern, budget, interpretability, preprocessing, strict ANN, algorithm exclusions.
2. **Recommendation results:** Ranking, symbolic points, ANN scores, explicit normalized/heuristic score interpretation, explanation for each candidate, factual profile, original meta-feature details, validation notes, JSON download. Tied candidates are identified. Recommendations are not measured accuracy.
3. **Feedback & MetaDB:** Save the recommendation only after explicit metadata consent; optional 1–5 satisfaction rating. For real new datasets, record actual measured scores and a consistent protocol. Once all candidates have scores, verify that the data is new and check the review box before merging. The original SQLite database is updated through the existing guarded merger. Unlabeled feedback ratings do not become performance labels. Existing source data and ANN weights remain unchanged.
4. **System status:** Show the original task database files, dataset/meta/score counts and schema compatibility. Export the merged wide-format MetaDB for later training.

The user chooses the task and target/reference label explicitly. No raw dataset is persisted by the GUI or feedback system except a transient local temporary file used while collecting feedback, which is automatically deleted. The local application binds to loopback only and rejects foreign browser origins. It is not designed for public hosting or multi-user access. Larger CSVs should use the existing CLI. Do not expose this server publicly.

## Tests

Run all original and GUI tests:

```bash
python3 -m unittest discover -s tests -v
```

29 tests passed in the development environment (the original 24 and 5 new HTTP integration tests). Tested: asset serving, manual classification, automatic hybrid prediction, upload header detection, consent, score recording, reviewed merge, export, duplicate merge protection, origin checks. Test fixtures and databases are temporary and are never included in the add-on.

The JavaScript syntax and HTML reference integrity were checked. The headless browser executable was unavailable in the development environment, so real browser visual layout and click-level browser automation could not be verified here. The application is responsive by design and intended to run in a normal browser on your Mac. Research performance and readiness for retraining remain subject to the original validation limitations.
