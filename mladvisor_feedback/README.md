# MLADVISOR : apprentissage par feedback

## Principe
recommander → l'utilisateur exécute un ou plusieurs algorithmes → il renvoie les scores réels →
réentraînement (données initiales + feedbacks, poids 2) → la nouvelle version n'est activée que
si son NDCG@3 en validation croisée ne baisse pas de plus de 0,005. Retour arrière possible.

| ANN | Tâche | Score à renvoyer | Algorithmes min. par dataset |
|---|---|---|---|
| ann1 | régression | RMSE | 2 |
| ann2 | clustering | ARI | 1 |
| ann3 | classification | accuracy (0 à 1) | 2 |
| ann4 | anomalies | AP (0 à 1) | 2 |

## Démarrage
    pip install -r requirements.txt
    python cli.py status ann3
    python cli.py recommend ann3 mon_dataset.csv --cible classe
    python cli.py feedback ann3 1 "Random Forest=0.91" "KNN=0.84"
    python cli.py retrain ann3          # attend 10 nouveaux feedbacks (--forcer sinon)
    python cli.py rollback ann3 1

## ANN1 : votre modèle entraîné
Il est importé comme version 1 (`python importer_ann1.py ANN1.joblib`, déjà fait).
Recommandation et feedback fonctionnent. Avant le premier réentraînement, il faut les
méta-features des données initiales, absentes de ANN1.joblib et du CSV :

    python completer_meta_regression.py chemin/vers/data/regression_aug
    python cli.py retrain ann1

## Depuis votre application
    from mladvisor import service
    from mladvisor.meta import meta_classification
    r = service.recommander("ann3", meta_classification(df, "target"), dataset="ventes")
    service.ajouter_feedback("ann3", r["id"], {"Random Forest": 0.91, "KNN": 0.84})
    service.reentrainer("ann3")

## Tables SQLite
`datasets`, `scores_initiaux` (entraînement), `recommandations`, `feedback`, `versions`, `info`.

## Fichiers
`init_db.py` (création des bases), `mladvisor/` (config, db, meta, model, service), `cli.py`,
`test_feedback.py`, `models/annX/vN.joblib` (scalers + poids).

## Différences avec vos notebooks
- Les modèles v1 d'ann2, ann3 et ann4 sont réentraînés par ce code (mêmes architectures), ce ne sont pas vos fichiers sauvegardés.
- Les scores non mesurés sont ignorés dans la perte (masquage).
- ann3 utilise T = 0,1 (à remplacer par votre `T_final` dans `config.py`).
- ann1 et ann2 : MSE ; ann3 et ann4 : ListNet / softmax.
- Lancez un seul réentraînement à la fois par ANN.
