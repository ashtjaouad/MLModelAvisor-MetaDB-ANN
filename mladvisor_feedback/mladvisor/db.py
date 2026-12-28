"""Base SQLite : une base par ANN."""
import json, sqlite3
from contextlib import contextmanager
from . import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS info(cle TEXT PRIMARY KEY, valeur TEXT);
CREATE TABLE IF NOT EXISTS datasets(
    id TEXT PRIMARY KEY, groupe TEXT NOT NULL,
    meta TEXT);                              -- méta-features en JSON (NULL = à calculer)
CREATE TABLE IF NOT EXISTS scores_initiaux(
    dataset_id TEXT REFERENCES datasets(id), algo TEXT, score REAL,
    PRIMARY KEY(dataset_id, algo));
CREATE TABLE IF NOT EXISTS recommandations(
    id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT DEFAULT CURRENT_TIMESTAMP,
    dataset TEXT, meta TEXT NOT NULL, predictions TEXT NOT NULL, version INTEGER);
CREATE TABLE IF NOT EXISTS feedback(
    id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT DEFAULT CURRENT_TIMESTAMP,
    recommandation_id INTEGER NOT NULL REFERENCES recommandations(id),
    algo TEXT NOT NULL, score REAL NOT NULL, note INTEGER CHECK(note BETWEEN 1 AND 5),
    commentaire TEXT, version_utilisee INTEGER);   -- 1re version entraînée avec ce feedback
CREATE TABLE IF NOT EXISTS versions(
    version INTEGER PRIMARY KEY, date TEXT DEFAULT CURRENT_TIMESTAMP, chemin TEXT,
    n_initial INTEGER, n_feedback INTEGER, ndcg_ancien REAL, ndcg_nouveau REAL,
    active INTEGER DEFAULT 0);
"""

@contextmanager
def ouvrir(ann):
    C.DB.mkdir(exist_ok=True)
    con = sqlite3.connect(C.DB / f"{ann}.sqlite", timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        with con:               # commit ou rollback automatique
            yield con
    finally:
        con.close()

def algos(con):
    return json.loads(con.execute("SELECT valeur FROM info WHERE cle='algos'").fetchone()[0])

def features(con):
    return json.loads(con.execute("SELECT valeur FROM info WHERE cle='features'").fetchone()[0])
