"""ANN1 : calcule les 12 méta-features depuis les fichiers bruts.
Usage : python completer_meta_regression.py ../data/regression_aug"""
import json, sys
from pathlib import Path
import pandas as pd
from mladvisor import db
from mladvisor.meta import meta_regression

dossier = Path(sys.argv[1])
with db.ouvrir("ann1") as con:
    ids = [r[0] for r in con.execute("SELECT id FROM datasets WHERE meta IS NULL")]
absents = 0
for i, nom in enumerate(ids, 1):
    f = dossier / f"{nom}.csv"
    if not f.exists():
        absents += 1
        continue
    meta = meta_regression(pd.read_csv(f))
    with db.ouvrir("ann1") as con:
        con.execute("UPDATE datasets SET meta=? WHERE id=?", (json.dumps(meta), nom))
    if i % 50 == 0:
        print(i, "/", len(ids))
print("Terminé. Fichiers introuvables :", absents)
