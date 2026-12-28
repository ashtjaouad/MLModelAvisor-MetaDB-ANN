"""Boucle de feedback : recommander -> feedback -> réentraîner -> activer / revenir."""
import hashlib, json
import joblib, numpy as np
from sklearn.model_selection import GroupKFold
from . import config as C, db, model

def _active(con):
    return con.execute("SELECT * FROM versions WHERE active=1").fetchone()

def _charger(ann, con):
    """Exemples initiaux + feedbacks. Retourne aussi la version qui a utilisé chaque exemple."""
    algos, feats = db.algos(con), db.features(con)
    if con.execute("SELECT 1 FROM datasets WHERE meta IS NULL").fetchone() and \
            not con.execute("SELECT 1 FROM datasets WHERE meta IS NOT NULL").fetchone():
        raise RuntimeError(f"{ann} : méta-features initiales absentes, réentraînement bloqué. "
                           "Lancez completer_meta_regression.py")
    ex = []   # (meta, scores, groupe, est_feedback, nouveau)
    connus = {}
    for r in con.execute("SELECT * FROM datasets WHERE meta IS NOT NULL ORDER BY id"):
        meta = json.loads(r["meta"])
        sc = dict(con.execute("SELECT algo, score FROM scores_initiaux WHERE dataset_id=?",
                              (r["id"],)).fetchall())
        connus.setdefault(_cle(meta, feats), r["groupe"])
        ex.append((meta, sc, r["groupe"], False, False))
    fb = {}
    q = """SELECT f.*, r.meta, r.dataset FROM feedback f
           JOIN recommandations r ON r.id=f.recommandation_id ORDER BY f.id"""
    for r in con.execute(q):
        meta = json.loads(r["meta"])
        cle = (r["dataset"], _cle(meta, feats))     # même dataset : on fusionne
        e = fb.setdefault(cle, [meta, {}, False])
        e[1][r["algo"]] = r["score"]                # le score le plus récent gagne
        e[2] |= r["version_utilisee"] is None
    for (_, k), (meta, sc, nouveau) in fb.items():
        if len(sc) >= C.TACHES[ann]["min_algos"]:
            ex.append((meta, sc, connus.get(k, "fb_" + k), True, nouveau))
    if not ex:
        raise RuntimeError(f"{ann} : aucune méta-feature. Pour ann1, lancez d'abord "
                           "completer_meta_regression.py")
    X = np.array([[e[0][f] for f in feats] for e in ex], "float64")
    S = np.array([[e[1].get(a, np.nan) for a in algos] for e in ex], "float64")
    G = np.array([e[2] for e in ex])
    F = np.array([e[3] for e in ex])
    N = np.array([e[4] for e in ex])
    return algos, X, S, G, F, N

def _cle(meta, feats):
    texte = "|".join(f"{float(meta[f]):.8g}" for f in feats)
    return hashlib.sha1(texte.encode()).hexdigest()[:12]

def reentrainer(ann, forcer=False, plis=5):
    with db.ouvrir(ann) as con:
        algos, X, S, G, F, N = _charger(ann, con)
        actif = _active(con)
        nouveaux = int(N.sum())
        if actif and nouveaux < C.MIN_NOUVEAUX and not forcer:
            return {"statut": "attente", "nouveaux_feedbacks": nouveaux,
                    "requis": C.MIN_NOUVEAUX}
        dernier_fb = con.execute("SELECT COALESCE(MAX(id),0) FROM feedback").fetchone()[0]
    Y = model.cibles(ann, S)
    poids = np.where(F, C.POIDS_FEEDBACK, 1.0).astype("float32")

    # Comparaison équitable : mêmes plis, avec et sans les NOUVEAUX feedbacks
    ancien = nouveau = None
    if actif and nouveaux:
        Pa, Pn = np.zeros_like(S), np.zeros_like(S)
        for tr, te in GroupKFold(min(plis, len(set(G)))).split(X, groups=G):
            base = tr[~N[tr]]
            for P, idx in ((Pa, base), (Pn, tr)):
                ens = model.entrainer(ann, X[idx], Y[idx], G[idx], poids[idx], graines=2)
                P[te] = model.predire(ann, ens, X[te], len(algos))
        ancien, nouveau = model.ndcg3(ann, Pa, S), model.ndcg3(ann, Pn, S)

    activer = ancien is None or nouveau >= ancien - C.TOLERANCE
    ensemble = model.entrainer(ann, X, Y, G, poids)
    with db.ouvrir(ann) as con:
        v = con.execute("SELECT COALESCE(MAX(version),0)+1 FROM versions").fetchone()[0]
        dossier = C.MODELS / ann
        dossier.mkdir(parents=True, exist_ok=True)
        joblib.dump(ensemble, dossier / f"v{v}.joblib", compress=3)
        if activer:
            con.execute("UPDATE versions SET active=0")
            con.execute("UPDATE feedback SET version_utilisee=? "
                        "WHERE version_utilisee IS NULL AND id<=?", (v, dernier_fb))
        con.execute("INSERT INTO versions(version,chemin,n_initial,n_feedback,ndcg_ancien,"
                    "ndcg_nouveau,active) VALUES(?,?,?,?,?,?,?)",
                    (v, f"{ann}/v{v}.joblib", int((~F).sum()), int(F.sum()),
                     ancien, nouveau, int(activer)))
    return {"statut": "activée" if activer else "rejetée", "version": v,
            "ndcg_ancien": ancien, "ndcg_nouveau": nouveau}

def recommander(ann, meta, dataset=None, k=3):
    """Retourne l'identifiant de la recommandation (à garder pour le feedback) et le Top-k."""
    with db.ouvrir(ann) as con:
        actif = _active(con)
        if not actif:
            raise RuntimeError(f"{ann} : aucun modèle. Lancez : python cli.py train {ann}")
        algos, feats = db.algos(con), db.features(con)
        x = np.array([[meta[f] for f in feats]], "float64")
        ens = joblib.load(C.MODELS / actif["chemin"])
        p = model.predire(ann, ens, x, len(algos))[0]
        preds = {algos[i]: round(float(p[i]), 5) for i in np.argsort(-p)}
        rid = con.execute("INSERT INTO recommandations(dataset,meta,predictions,version) "
                          "VALUES(?,?,?,?)",
                          (dataset, json.dumps({f: float(meta[f]) for f in feats}),
                           json.dumps(preds), actif["version"])).lastrowid
    return {"id": rid, "top": list(preds)[:k], "scores_predits": preds}

def ajouter_feedback(ann, recommandation_id, scores, note=None, commentaire=None):
    """scores : {algo: score réellement mesuré} (RMSE, ARI, accuracy ou AP)."""
    with db.ouvrir(ann) as con:
        algos = db.algos(con)
        if not con.execute("SELECT 1 FROM recommandations WHERE id=?",
                           (recommandation_id,)).fetchone():
            raise ValueError("Recommandation inconnue")
        for a, s in scores.items():
            if a not in algos:
                raise ValueError(f"Algorithme inconnu : {a}. Choix : {algos}")
            bas, haut = {"ann1": (0, np.inf), "ann2": (-1, 1)}.get(ann, (0, 1))
            if not (np.isfinite(s) and bas <= s <= haut):
                raise ValueError(f"Score invalide pour {a} : {s}")
            con.execute("INSERT INTO feedback(recommandation_id,algo,score,note,commentaire) "
                        "VALUES(?,?,?,?,?)", (recommandation_id, a, float(s), note, commentaire))
    return len(scores)

def revenir(ann, version):
    with db.ouvrir(ann) as con:
        if not con.execute("SELECT 1 FROM versions WHERE version=?", (version,)).fetchone():
            raise ValueError("Version inconnue")
        con.execute("UPDATE versions SET active=(version=?)", (version,))

def etat(ann):
    with db.ouvrir(ann) as con:
        un = lambda q: con.execute(q).fetchone()[0]
        return {"datasets": un("SELECT COUNT(*) FROM datasets"),
                "avec_meta": un("SELECT COUNT(meta) FROM datasets"),
                "recommandations": un("SELECT COUNT(*) FROM recommandations"),
                "feedbacks": un("SELECT COUNT(*) FROM feedback"),
                "version_active": un("SELECT MAX(version) FROM versions WHERE active=1")}
