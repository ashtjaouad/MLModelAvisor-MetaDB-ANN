"""Description des 4 systèmes de recommandation (un par ANN)."""
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DATA, DB, MODELS = RACINE.parent / "data", RACINE.parent / "database", RACINE / "models"

# sens : "min" = plus petit est meilleur ; min_algos : scores nécessaires dans un feedback
TACHES = {
    "ann1": dict(nom="regression", csv="Regression/advisor_training_table_regression_aug.csv",
                 sens="min", min_algos=2, couches=[64, 32], dropouts=[0.2, 0], graines=3),
    "ann2": dict(nom="clustering", csv="Clustering/clustering_evaluation.csv",
                 sens="max", min_algos=1, couches=[64, 32], dropouts=[0.2, 0], graines=3),
    "ann3": dict(nom="classification", csv="Classification/classification_evaluation.csv",
                 sens="max", min_algos=2, couches=[64, 64, 32, 16], dropouts=[0.2, 0.2, 0, 0],
                 graines=5, temperature=0.1),
    "ann4": dict(nom="anomalies", csv="anomaly/meta_adbench_4algos.csv",
                 sens="max", min_algos=2, couches=[64, 32], dropouts=[0.3, 0], graines=3),
}

FEATURES_ANN1 = ["log_n", "log_p", "ratio", "corr_max", "corr_moy", "skew_y", "kurt_y",
                 "r2_lin", "r2_arbre", "r2_knn", "arbre_moins_lin", "knn_moins_lin"]
FEATURES_ANN2 = ["n_samples", "n_input_features", "reference_k"]
FEATURES_ANN3 = ["n_samples", "n_features_reported", "n_numeric_features_reported",
                 "n_categorical_features_reported", "n_missing_values_reported",
                 "n_classes", "missing_ratio"]
ALGOS_ANN4 = ["IsolationForest", "LOF", "OneClassSVM", "EllipticEnvelope"]

POIDS_FEEDBACK = 2.0      # poids d'un exemple de feedback par rapport à un exemple initial
MIN_NOUVEAUX = 10         # nouveaux feedbacks avant un réentraînement
TOLERANCE = 0.005         # baisse de NDCG@3 tolérée pour activer une nouvelle version
