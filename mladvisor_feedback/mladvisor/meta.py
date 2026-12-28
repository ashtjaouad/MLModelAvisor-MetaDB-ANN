"""Calcul des méta-features d'un nouveau dataset (mêmes formules que les notebooks)."""
import numpy as np, pandas as pd
from scipy.stats import skew, kurtosis, rankdata
from sklearn.covariance import EllipticEnvelope
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor, LocalOutlierFactor, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.tree import DecisionTreeRegressor
from .config import ALGOS_ANN4 as ALGOS

def meta_regression(d, cible="target"):
    d = d.rename(columns={cible: "target"})
    X, y = d.drop(columns="target"), d["target"]
    n, p = X.shape
    corr = X.corrwith(y).abs().fillna(0)
    f = {"log_n": np.log(n), "log_p": np.log(p), "ratio": p / n,
         "corr_max": corr.max(), "corr_moy": corr.mean(),
         "skew_y": y.skew(), "kurt_y": y.kurt()}
    s = d.sample(min(len(d), 2000), random_state=42)
    Xs, ys = s.drop(columns="target"), s["target"]
    cv = KFold(3, shuffle=True, random_state=42)
    petits = {"r2_lin": LinearRegression(),
              "r2_arbre": DecisionTreeRegressor(max_depth=3, random_state=42),
              "r2_knn": make_pipeline(StandardScaler(), KNeighborsRegressor(5))}
    for nom, m in petits.items():
        f[nom] = max(cross_val_score(m, Xs, ys, cv=cv, scoring="r2").mean(), -1)
    f["arbre_moins_lin"] = f["r2_arbre"] - f["r2_lin"]
    f["knn_moins_lin"] = f["r2_knn"] - f["r2_lin"]
    return {k: float(v) if np.isfinite(v) else 0.0 for k, v in f.items()}

def meta_clustering(d, k):
    """d : variables seules ; k : nombre de clusters demandé."""
    return {"n_samples": len(d), "n_input_features": d.shape[1], "reference_k": int(k)}

def meta_classification(d, cible="target"):
    y, data = d[cible], d.drop(columns=cible)
    n, p = data.shape
    num = data.select_dtypes("number").shape[1]
    manquants = int(data.isna().sum().sum())
    return {"n_samples": n, "n_features_reported": p + 1, "n_numeric_features_reported": num,
            "n_categorical_features_reported": p - num + 1,
            "n_missing_values_reported": manquants, "n_classes": int(y.nunique()),
            "missing_ratio": manquants / (n * p)}

def _detecteurs(Z, seed):
    def ell():
        return -EllipticEnvelope(random_state=seed).fit(Z).score_samples(Z)
    fonctions = [
        lambda: -IsolationForest(random_state=seed).fit(Z).score_samples(Z),
        lambda: -LocalOutlierFactor(n_neighbors=20).fit(Z).negative_outlier_factor_,
        lambda: -OneClassSVM(nu=0.1, gamma="scale").fit(Z).decision_function(Z),
        ell]
    S = []
    for f in fonctions:
        try:
            S.append(np.nan_to_num(f()))
        except Exception:
            S.append(np.zeros(len(Z)))
    return np.array(S)

def meta_anomalies(d, seed=0):
    """d : variables numériques seules, sans la colonne des labels."""
    X = np.nan_to_num(np.asarray(d, "float64"))
    if len(X) > 2000:
        X = X[np.random.default_rng(seed).choice(len(X), 2000, replace=False)]
    Z = np.clip(StandardScaler().fit_transform(X), -10, 10)
    if Z.shape[1] > 50:
        Z = PCA(50, random_state=seed).fit_transform(Z)
    S = _detecteurs(Z, seed)
    n, d_ = X.shape
    corr = np.nan_to_num(np.corrcoef(Z, rowvar=False)) if Z.shape[1] > 1 else np.ones((1, 1))
    hors = np.abs(corr[np.triu_indices_from(corr, 1)]) if len(corr) > 1 else np.zeros(1)
    var = PCA().fit(Z).explained_variance_ratio_
    dist = NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z)[0][:, 1:].mean(1)
    sk, ku = np.abs(np.nan_to_num(skew(Z))), np.nan_to_num(kurtosis(Z))
    f = {"log_n": np.log(n), "log_d": np.log(d_), "d_sur_n": d_ / n,
         "binaires": np.mean([len(np.unique(c)) <= 2 for c in X.T]),
         "uniques": np.median([len(np.unique(c)) / n for c in X.T]),
         "asym": np.log1p(np.median(sk)), "asym_max": np.log1p(sk.max()),
         "kurt": np.sign(np.median(ku)) * np.log1p(abs(np.median(ku))),
         "corr_moy": hors.mean(), "pca1": var[0],
         "dim_eff": np.searchsorted(np.cumsum(var), 0.9) / len(var),
         "knn_cv": dist.std() / (dist.mean() + 1e-9),
         "knn_queue": np.quantile(dist, 0.99) / (np.median(dist) + 1e-9)}
    feats = {f"f_{k}": v for k, v in f.items()}
    R = np.array([rankdata(s) for s in S])
    C = np.nan_to_num(np.corrcoef(R))
    consensus = R.mean(0)
    k = max(10, n // 20)
    tops = [set(np.argsort(-s)[:k]) for s in S]
    for i, a in enumerate(ALGOS):
        s = (S[i] - np.median(S[i])) / (np.subtract(*np.percentile(S[i], [75, 25])) + 1e-9)
        s = np.clip(s, -50, 50)
        feats[f"l_skew_{a}"] = np.nan_to_num(skew(s))
        feats[f"l_queue_{a}"] = np.log1p(max(0, np.quantile(s, 0.95)))
        feats[f"l_consensus_{a}"] = np.nan_to_num(np.corrcoef(R[i], consensus)[0, 1])
        for j in range(i + 1, 4):
            feats[f"l_corr_{i}{j}"] = C[i, j]
            feats[f"l_top_{i}{j}"] = len(tops[i] & tops[j]) / k
    return {k: float(v) for k, v in feats.items()}

CALCUL = {"ann1": meta_regression, "ann2": meta_clustering,
          "ann3": meta_classification, "ann4": meta_anomalies}
