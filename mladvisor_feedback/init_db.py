"""Crée les 4 bases SQLite à partir des datasets d'entraînement (ne supprime rien d'existant)."""
import json
import pandas as pd
from mladvisor import config as C, db

def preparer(ann):
    """Retourne (scores pivotés, groupes, méta ou None, noms des features)."""
    df = pd.read_csv(C.DATA / C.TACHES[ann]["csv"])
    if ann == "ann4":
        algos = C.ALGOS_ANN4
        df["id"] = df.dataset + "_rep" + df.rep.astype(str)
        d = df.set_index("id")
        feats = [c for c in df.columns if c[:2] in ("f_", "l_")]
        S = d[[f"ap_{a}" for a in algos]].set_axis(algos, axis=1)
        return S, d.parent, d[feats], feats
    if ann == "ann1":
        df = df[df.source == "PMLB_augmented"].copy()
        df["dataset_id"] = df.dataset_id.str.replace("regression_pmlb_", "", regex=False)
        df["algorithm_label"] = df.algorithm_label.replace("Ridge Regression", "Lasso")
    S = df.pivot(index="dataset_id", columns="algorithm_label", values="score")
    g = df.groupby("dataset_id").first().loc[S.index]
    if ann == "ann1":
        return S, g.split_group, None, C.FEATURES_ANN1     # méta : fichiers bruts requis
    if ann == "ann2":
        meta = g[C.FEATURES_ANN2]
        return S, meta.astype(str).agg("|".join, axis=1), meta, C.FEATURES_ANN2
    S = S.dropna()
    g = g.loc[S.index]
    return S, pd.Series(S.index, index=S.index), g[C.FEATURES_ANN3].fillna(0), C.FEATURES_ANN3

for ann in C.TACHES:
    S, G, M, feats = preparer(ann)
    with db.ouvrir(ann) as con:
        con.executescript(db.SCHEMA)
        for cle, val in (("tache", C.TACHES[ann]["nom"]), ("algos", json.dumps(list(S.columns))),
                         ("features", json.dumps(feats))):
            con.execute("INSERT OR IGNORE INTO info VALUES(?,?)", (cle, val))
        for i in S.index:
            meta = None if M is None else json.dumps({f: float(M.at[i, f]) for f in feats})
            con.execute("INSERT OR IGNORE INTO datasets VALUES(?,?,?)", (i, str(G[i]), meta))
            con.executemany("INSERT OR IGNORE INTO scores_initiaux VALUES(?,?,?)",
                            [(i, a, float(S.at[i, a])) for a in S.columns if pd.notna(S.at[i, a])])
    print(ann, len(S), "datasets,", list(S.columns))
