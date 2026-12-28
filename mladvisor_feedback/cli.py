"""Exemples :
  python cli.py train ann3
  python cli.py recommend ann3 mon_fichier.csv --cible classe
  python cli.py recommend ann2 mon_fichier.csv --k 4
  python cli.py feedback ann3 1 "Random Forest=0.91" "KNN=0.84" --note 4
  python cli.py retrain ann3
  python cli.py rollback ann3 1
  python cli.py status ann3
"""
import argparse, hashlib
from pathlib import Path
import pandas as pd
from mladvisor import service
from mladvisor.meta import CALCUL

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
p.add_argument("action", choices=["train", "recommend", "feedback", "retrain", "rollback", "status"])
p.add_argument("ann", choices=["ann1", "ann2", "ann3", "ann4"])
p.add_argument("args", nargs="*")
p.add_argument("--cible", default="target", help="colonne cible / labels à exclure")
p.add_argument("--k", type=int, help="ann2 : nombre de clusters")
p.add_argument("--note", type=int)
p.add_argument("--forcer", action="store_true")
a = p.parse_intermixed_args()

if a.action in ("train", "retrain"):
    print(service.reentrainer(a.ann, forcer=a.forcer or a.action == "train"))
elif a.action == "status":
    print(service.etat(a.ann))
elif a.action == "rollback":
    service.revenir(a.ann, int(a.args[0])); print("Version active :", a.args[0])
elif a.action == "recommend":
    chemin = Path(a.args[0])
    d = pd.read_csv(chemin)
    if a.ann in ("ann1", "ann3"):
        meta = CALCUL[a.ann](d, a.cible)
    else:
        d = d.drop(columns=a.cible, errors="ignore")
        if a.ann == "ann2":
            if not a.k:
                p.error("ann2 exige --k")
            meta = CALCUL[a.ann](d, a.k)
        else:
            meta = CALCUL[a.ann](d)
    empreinte = hashlib.sha1(chemin.read_bytes()).hexdigest()[:10]
    r = service.recommander(a.ann, meta, dataset=f"{chemin.stem}_{empreinte}")
    print("Recommandation n°", r["id"], "\nTop-3 :", r["top"])
else:
    rid, paires = int(a.args[0]), a.args[1:]
    scores = {x.rsplit("=", 1)[0]: float(x.rsplit("=", 1)[1]) for x in paires}
    print(service.ajouter_feedback(a.ann, rid, scores, note=a.note), "score(s) enregistré(s)")
