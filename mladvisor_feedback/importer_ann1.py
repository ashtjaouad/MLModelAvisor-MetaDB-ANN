"""Importe votre modèle ANN1.joblib comme version active d'ANN1.
Usage : python importer_ann1.py ANN1.joblib"""
import json, sys
import joblib
from mladvisor import config as C, db

b = joblib.load(sys.argv[1])
with db.ouvrir("ann1") as con:
    if b["features"] != db.features(con) or sorted(b["algos"]) != sorted(db.algos(con)):
        raise SystemExit("Features ou algorithmes différents de la base : import annulé.")
    if b["algos"] != db.algos(con):              # l'ordre des sorties du modèle fait foi
        if con.execute("SELECT 1 FROM versions").fetchone():
            raise SystemExit("Des versions existent avec un autre ordre : import annulé.")
        con.execute("UPDATE info SET valeur=? WHERE cle='algos'", (json.dumps(b["algos"]),))
    v = con.execute("SELECT COALESCE(MAX(version),0)+1 FROM versions").fetchone()[0]
    dossier = C.MODELS / "ann1"
    dossier.mkdir(parents=True, exist_ok=True)
    joblib.dump([(b["scaler"], w) for w in b["weights"]], dossier / f"v{v}.joblib", compress=3)
    con.execute("UPDATE versions SET active=0")
    con.execute("INSERT INTO versions(version,chemin,active) VALUES(?,?,1)", (v, f"ann1/v{v}.joblib"))
print("Modèle importé : version", v)
