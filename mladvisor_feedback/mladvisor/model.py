"""Cibles, entraînement (scores manquants masqués), prédiction et métriques."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np, tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from . import config as C

def transformer_x(ann, X):
    X = np.asarray(X, "float64")
    return np.log1p(X) if ann in ("ann2", "ann3") else X

def cibles(ann, S):
    """S : scores bruts (n x algos), NaN = non mesuré. Retourne Y (NaN conservés)."""
    obs = ~np.isnan(S)
    mini = np.where(obs, S, np.inf).min(1, keepdims=True)
    maxi = np.where(obs, S, -np.inf).max(1, keepdims=True)
    if ann == "ann1":                                    # RMSE : meilleur = 1
        Y = (mini + 1e-12) / (S + 1e-12)
    elif ann == "ann2":                                  # ARI
        Y = np.clip(S, 0, 1)
    elif ann == "ann3":                                  # min-max puis ListNet
        e = maxi - mini
        Y = np.where(e > 0, (S - mini) / np.where(e > 0, e, 1), 1)
        T = C.TACHES[ann]["temperature"]
        p = np.where(obs, np.exp((Y - 1) / T), 0)
        Y = p / p.sum(1, keepdims=True)
    else:                                                # AP : distribution sur les 4
        p = np.where(obs, np.exp((S - maxi) / 0.05), 0)
        Y = p / p.sum(1, keepdims=True)
    return np.where(obs, Y, np.nan).astype("float32")

def _mse_masquee(y, p):
    m = tf.cast(y >= 0, tf.float32)                      # -1 = score non mesuré
    return tf.reduce_sum(m * tf.square(y - p), 1) / tf.reduce_sum(m, 1)

def _listnet_masquee(y, logits):
    m = tf.cast(y >= 0, tf.float32)
    logp = tf.nn.log_softmax(logits + (1 - m) * -1e9, axis=1)
    return -tf.reduce_sum(m * tf.maximum(y, 0) * logp, 1)

def creer(ann, n_entrees, n_algos):
    t = C.TACHES[ann]
    reg = tf.keras.regularizers.l2(1e-2 if ann == "ann4" else 1e-3)
    m = tf.keras.Sequential([tf.keras.layers.Input((n_entrees,))])
    for n, d in zip(t["couches"], t["dropouts"]):
        m.add(tf.keras.layers.Dense(n, activation="relu", kernel_regularizer=reg))
        if d:
            m.add(tf.keras.layers.Dropout(d))
    listwise = ann in ("ann3", "ann4")
    m.add(tf.keras.layers.Dense(n_algos, activation=None if listwise else "sigmoid"))
    opt = (tf.keras.optimizers.AdamW(0.003, weight_decay=1e-3) if ann == "ann4"
           else tf.keras.optimizers.Adam(0.005))
    m.compile(optimizer=opt, loss=_listnet_masquee if listwise else _mse_masquee)
    return m

def _preparer(ann, sc, X):
    Z = sc.transform(transformer_x(ann, X))
    if ann == "ann4":
        Z = np.clip(Z, -4, 4)
    return Z.astype("float32")

def entrainer(ann, X, Y, groupes, poids, graines=None):
    """Retourne un ensemble de modèles : [(scaler, poids_keras), ...]."""
    ensemble = []
    Yf = np.nan_to_num(Y, nan=-1.0)
    for seed in range(graines or C.TACHES[ann]["graines"]):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        sc = StandardScaler().fit(transformer_x(ann, X))
        Z = _preparer(ann, sc, X)
        m = creer(ann, Z.shape[1], Y.shape[1])
        if ann == "ann4":                                # 60 epochs fixes, comme le notebook
            m.fit(Z, Yf, sample_weight=poids, epochs=60, batch_size=64, verbose=0)
        else:
            a, v = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed)
                        .split(Z, groups=groupes))
            stop = tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)
            m.fit(Z[a], Yf[a], sample_weight=poids[a],
                  validation_data=(Z[v], Yf[v], poids[v]),
                  epochs=300, batch_size=32, callbacks=[stop], verbose=0)
        ensemble.append((sc, m.get_weights()))
    return ensemble

def predire(ann, ensemble, X, n_algos):
    preds, m = [], None
    for sc, w in ensemble:
        Z = _preparer(ann, sc, X)
        m = m or creer(ann, Z.shape[1], n_algos)
        m.set_weights(w)
        p = m(Z, training=False)
        if ann in ("ann3", "ann4"):
            p = tf.nn.softmax(p, axis=1)
        preds.append(p.numpy())
    return np.mean(preds, axis=0)

def ndcg3(ann, P, S):
    """NDCG@3 moyen, calculé sur les seuls algorithmes mesurés de chaque dataset."""
    res = []
    for p, s in zip(P, S):
        obs = ~np.isnan(s)
        if obs.sum() < 2:
            continue
        p, s = p[obs], s[obs]
        if C.TACHES[ann]["sens"] == "min":
            rel = s.min() / (s + 1e-12)
        else:
            rel = np.clip(s, 0, None)
        k = min(3, len(s))
        d = 1 / np.log2(np.arange(2, k + 2))
        ideal = (np.sort(rel)[::-1][:k] * d).sum()
        if ideal > 0:
            res.append((rel[np.argsort(-p)][:k] * d).sum() / ideal)
    return float(np.mean(res)) if res else float("nan")
