"""Test de bout en bout sur une COPIE temporaire (vos bases ne sont pas modifiées).
ann1 reçoit des méta-features fictives, uniquement pour vérifier le code."""
import json, shutil, sys, tempfile
from pathlib import Path
import numpy as np
from mladvisor import config as C, db, service

tmp = Path(tempfile.mkdtemp())
shutil.copytree(C.DB, tmp / "db"); shutil.copytree(C.MODELS, tmp / "models")
C.DB, C.MODELS = tmp / "db", tmp / "models"
rng = np.random.default_rng(0)
for t in C.TACHES.values():
    t["graines"] = 2      # test plus rapide

for ann in sys.argv[1:] or list(C.TACHES):
    with db.ouvrir(ann) as con:
        feats, algos = db.features(con), db.algos(con)
        for (i,) in con.execute("SELECT id FROM datasets WHERE meta IS NULL").fetchall():
            con.execute("UPDATE datasets SET meta=? WHERE id=?",
                        (json.dumps({f: float(rng.random()) for f in feats}), i))
        actif = con.execute("SELECT 1 FROM versions WHERE active=1").fetchone()
    if not actif:
        service.reentrainer(ann, forcer=True)
    for n in range(C.MIN_NOUVEAUX):
        meta = {f: float(rng.random() * 5 + 2) for f in feats}
        r = service.recommander(ann, meta, dataset=f"test{n}")
        service.ajouter_feedback(ann, r["id"], {a: float(rng.random()) for a in algos[:3]})
    res = service.reentrainer(ann, plis=2)
    assert res["statut"] in ("activée", "rejetée") and res["ndcg_nouveau"] is not None
    if res["statut"] == "activée":
        assert service.reentrainer(ann)["statut"] == "attente"
    service.revenir(ann, 1)
    assert service.etat(ann)["version_active"] == 1
    print(ann, "OK", res)
shutil.rmtree(tmp)
