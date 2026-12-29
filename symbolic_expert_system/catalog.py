"""Canonical candidate names match the saved original ANN output contracts."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Algorithm:
    name: str
    description: str
    preparation: str

TASKS = {
    "regression": (
        Algorithm("Decision Tree", "Interpretable nonlinear splits; may overfit.", "Encode categories and handle missing values as required."),
        Algorithm("GAM", "Smooth additive relationships; less flexible for interactions.", "Use numeric or suitable factor terms and handle missing values."),
        Algorithm("Random Forest", "Nonlinear interactions and robust ensemble.", "Encode categories and handle missing values as required."),
        Algorithm("Lasso", "Sparse linear coefficients; useful for feature selection.", "Scale numeric predictors, encode categories and impute missing values."),
        Algorithm("XGBoost", "Flexible boosted trees; tuning and runtime can be substantial.", "Use compatible encoding and evaluate hyperparameters."),
    ),
    "clustering": (
        Algorithm("BIRCH", "Memory-efficient hierarchical summary of samples.", "Scale numeric features; check whether geometry suits Euclidean distance."),
        Algorithm("Gaussian Mixture", "Probabilistic elliptical clusters.", "Scale features; check covariance conditioning and fit."),
        Algorithm("Hierarchical Ward", "Merge-based compact Euclidean clusters.", "Scale numeric features; watch quadratic memory on large data."),
        Algorithm("K-Means", "Fast centroid-based compact clusters.", "Scale numeric features; initialize several times."),
        Algorithm("Spectral Clustering", "Graph-based clustering for non-convex structures.", "Choose affinity and scale features; memory can be substantial."),
    ),
    "classification": (
        Algorithm("C4.5 Decision Tree", "Interpretable decision-tree family; benchmark is Weka C4.5, not CART.", "Use an actual C4.5-compatible implementation; check missing/category handling."),
        Algorithm("KNN", "Local distance-based classification.", "Scale, encode and impute; select k using validation."),
        Algorithm("Logistic Regression", "Linear, interpretable class decision model.", "Scale, encode and impute; tune regularization."),
        Algorithm("Naive Bayes", "Efficient probabilistic classifier with independence assumptions.", "Choose appropriate numeric/categorical likelihoods and handle missing data."),
        Algorithm("RBF SVM", "Nonlinear kernel classifier; can be expensive at scale.", "Scale, encode and impute; tune C and gamma."),
        Algorithm("Random Forest", "Flexible tree ensemble for interactions.", "Encode categories and handle missing values as required."),
    ),
    "anomaly": (
        Algorithm("IsolationForest", "Random partitioning for unusual observations.", "Use compatible numeric input; handle missing values."),
        Algorithm("LOF", "Local-density anomaly detector.", "Scale and handle missing values; choose neighborhood size."),
        Algorithm("OneClassSVM", "Nonlinear novelty/anomaly boundary.", "Scale numeric features; tune nu and gamma, watch runtime."),
        Algorithm("EllipticEnvelope", "Robust elliptical covariance model.", "Scale numeric features; check unimodal approximately elliptical data and covariance conditioning."),
    ),
}
ANN_IDS={"regression":"ann1","clustering":"ann2","classification":"ann3","anomaly":"ann4"}
METRICS={"regression":"RMSE (lower is better)","clustering":"ARI (higher is better)","classification":"accuracy (higher is better)","anomaly":"AP (higher is better)"}
ALIASES={"ann1":"regression","ann2":"clustering","ann3":"classification","ann4":"anomaly",
         "anomaly_detection":"anomaly","anomaly detection":"anomaly"}

def task_name(value):
    name=ALIASES.get(str(value).strip().lower(),str(value).strip().lower())
    if name not in TASKS: raise ValueError(f"Unknown task {value!r}; choose {', '.join(TASKS)}")
    return name

def algorithm_names(task):
    return tuple(a.name for a in TASKS[task_name(task)])
