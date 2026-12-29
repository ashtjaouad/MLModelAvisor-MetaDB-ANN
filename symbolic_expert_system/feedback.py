"""Consent-based MetaDB collection and reviewed append to the existing SQLite schema.

Never use ANN predictions, a satisfaction rating, or the recommendation itself
as a measured target. The source CSV is read locally but is not copied.
"""
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, math, sqlite3
import numpy as np
import pandas as pd
from .catalog import task_name, ANN_IDS, algorithm_names
from .profile import from_dataframe, split_input
from .ann_features import extract
from .ann_adapter import feature_contract, ROOT
from .advisor import advise_profile

METRIC = {"regression":"RMSE", "classification":"accuracy", "clustering":"ARI", "anomaly":"AP"}
CSV = {"regression":"Regression/advisor_training_table_regression_aug.csv",
       "classification":"Classification/classification_evaluation.csv",
       "clustering":"Clustering/clustering_evaluation.csv", "anomaly":"anomaly/meta_adbench_4algos.csv"}
STAGING = ROOT/"database"/"hybrid_feedback.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
 id TEXT PRIMARY KEY, task TEXT NOT NULL, dataset_hash TEXT NOT NULL, family TEXT NOT NULL,
 created TEXT NOT NULL, input_signature TEXT NOT NULL, meta TEXT NOT NULL, recommendations TEXT NOT NULL,
 scores TEXT NOT NULL DEFAULT '{}', protocol TEXT, rating INTEGER CHECK(rating BETWEEN 1 AND 5),
 comment TEXT, UNIQUE(task,dataset_hash)
);
CREATE TABLE IF NOT EXISTS promotions (
 submission_id TEXT NOT NULL, destination TEXT NOT NULL, promoted TEXT NOT NULL,
 PRIMARY KEY(submission_id,destination), FOREIGN KEY(submission_id) REFERENCES submissions(id)
);
"""
BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS info(cle TEXT PRIMARY KEY, valeur TEXT);
CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY,groupe TEXT NOT NULL,meta TEXT);
CREATE TABLE IF NOT EXISTS scores_initiaux(dataset_id TEXT REFERENCES datasets(id),
 algo TEXT,score REAL,PRIMARY KEY(dataset_id,algo));
CREATE TABLE IF NOT EXISTS recommandations(id INTEGER PRIMARY KEY AUTOINCREMENT,
 date TEXT DEFAULT CURRENT_TIMESTAMP,dataset TEXT,meta TEXT NOT NULL,predictions TEXT NOT NULL,version INTEGER);
CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY AUTOINCREMENT,date TEXT DEFAULT CURRENT_TIMESTAMP,
 recommandation_id INTEGER NOT NULL REFERENCES recommandations(id),algo TEXT NOT NULL,score REAL NOT NULL,
 note INTEGER CHECK(note BETWEEN 1 AND 5),commentaire TEXT,version_utilisee INTEGER);
CREATE TABLE IF NOT EXISTS versions(version INTEGER PRIMARY KEY,date TEXT DEFAULT CURRENT_TIMESTAMP,
 chemin TEXT,n_initial INTEGER,n_feedback INTEGER,ndcg_ancien REAL,ndcg_nouveau REAL,active INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS hybrid_provenance(dataset_id TEXT PRIMARY KEY REFERENCES datasets(id),
 source_hash TEXT NOT NULL, protocol TEXT NOT NULL, submission_id TEXT NOT NULL, reviewed_at TEXT NOT NULL);
"""
def now(): return datetime.now(timezone.utc).isoformat()
def dump(v): return json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False)
def db_path(task): return ROOT/"database"/f"{ANN_IDS[task_name(task)]}.sqlite"

@contextmanager
def connect(path, schema=None, must_exist=False):
    path=Path(path)
    if must_exist and not path.is_file(): raise ValueError(f"Database not found: {path}; restore it or run import-old.")
    path.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(path,timeout=30)
    con.row_factory=sqlite3.Row
    try:
        con.execute("PRAGMA foreign_keys=ON")
        if schema: con.executescript(schema)
        with con: yield con
    finally: con.close()

def contract(task):
    c=feature_contract(task)
    return c["features"],c["algorithms"]

def valid_meta(task,meta):
    feats,_=contract(task)
    if set(meta)!=set(feats): raise ValueError("Meta-feature names differ from the original ANN contract")
    result={f:float(meta[f]) for f in feats}
    if not all(math.isfinite(x) for x in result.values()): raise ValueError("Non-finite meta-feature")
    return result

def validate_scores(task,scores,complete=False):
    names=set(algorithm_names(task))
    if not scores or not set(scores)<=names: raise ValueError(f"Supply exact algorithm names from {sorted(names)}")
    if complete and set(scores)!=names: raise ValueError(f"Missing measured scores for {sorted(names-set(scores))}; kept in staging.")
    lo,hi={"regression":(0,math.inf),"clustering":(-1,1)}.get(task,(0,1))
    result={}
    for a,s in scores.items():
        if isinstance(s,bool): raise ValueError("Scores must be numeric")
        s=float(s)
        if not math.isfinite(s) or not lo<=s<=hi: raise ValueError(f"Invalid {METRIC[task]} for {a}: {s}")
        result[a]=s
    return result

def collect(csv,task,*,target=None,label=None,k=None,family=None,consent=False,staging=STAGING,recommendation=None):
    """Compute exact input meta-features, recommend, retain only meta + digest."""
    if not consent: raise ValueError("Explicit consent to retain meta-features is required")
    task=task_name(task)
    path=Path(csv)
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    # Stage identity includes task, raw byte hash; don't leak source paths.
    ident=f"{task}_{digest}"
    input_signature=hashlib.sha256(dump({"target":target,"label":label,"k":k}).encode()).hexdigest()
    import io
    data=pd.read_csv(io.BytesIO(raw)).reset_index(drop=True)
    facts=from_dataframe(data,task,target,label,k)
    X,y=split_input(data,task,target,label)
    meta=valid_meta(task,extract(task,X,y,k))
    family=(family or ident).strip()
    if not family: raise ValueError("Family cannot be empty")
    rec=recommendation if recommendation is not None else advise_profile(facts,mode="hybrid",meta=meta)
    if rec.get("task")!=task: raise ValueError("Recommendation task mismatch")
    if rec["status"]!="ok": raise ValueError("Cannot stage an invalid dataset profile")
    with connect(staging,SCHEMA) as c:
        c.execute("BEGIN IMMEDIATE")
        old=c.execute("SELECT meta,family,input_signature FROM submissions WHERE id=?",(ident,)).fetchone()
        if old:
            if json.loads(old["meta"])!=meta or old["family"]!=family or old["input_signature"]!=input_signature:
                raise ValueError("Dataset already staged with a different extraction/family; review the earlier entry")
        else:
            c.execute("INSERT INTO submissions(id,task,dataset_hash,family,created,input_signature,meta,recommendations) VALUES(?,?,?,?,?,?,?,?)",
                      (ident,task,digest,family,now(),input_signature,dump(meta),dump(rec)))
    return {"submission_id":ident,"task":task,"meta_features":meta,"recommendation":rec["top"],
            "metric":METRIC[task],"expected_algorithms":list(algorithm_names(task)),"staged":True}

def read_submission(c,ident):
    r=c.execute("SELECT * FROM submissions WHERE id=?",(ident,)).fetchone()
    if r is None: raise ValueError("Unknown submission ID")
    return r

def record(ident,*,scores=None,protocol=None,rating=None,comment=None,staging=STAGING):
    """Record satisfaction independently; scores require the actual evaluation protocol."""
    if rating is not None and (type(rating) is not int or not 1<=rating<=5):
        raise ValueError("Rating must be 1..5")
    if not scores and rating is None and comment is None:
        raise ValueError("Provide measured scores or a rating/comment")
    with connect(staging,SCHEMA) as c:
        c.execute("BEGIN IMMEDIATE")
        r=read_submission(c,ident)
        measured=json.loads(r["scores"])
        stored_protocol=r["protocol"]
        if scores:
            if not protocol or not protocol.strip(): raise ValueError("Describe the shared evaluation protocol (split/folds, seed, algorithm versions, preprocessing)")
            protocol=protocol.strip()
            if stored_protocol and protocol!=stored_protocol: raise ValueError("Cannot combine scores from different protocols")
            new=validate_scores(r["task"],scores)
            for a,s in new.items():
                if a in measured and measured[a]!=s: raise ValueError(f"Conflicting score for {a}; do not silently overwrite measured evidence")
            measured.update(new); stored_protocol=protocol
            if c.execute("SELECT 1 FROM promotions WHERE submission_id=?",(ident,)).fetchone() and measured!=json.loads(r["scores"]):
                raise ValueError("Promoted evidence is immutable")
        c.execute("UPDATE submissions SET scores=?,protocol=?,rating=?,comment=? WHERE id=?",
                  (dump(measured),stored_protocol,rating if rating is not None else r["rating"],
                   comment if comment is not None else r["comment"],ident))
    return {"submission_id":ident,"measured":len(measured),"required":len(algorithm_names(r["task"])),
            "ready_for_review":set(measured)==set(algorithm_names(r["task"])),"rating_is_not_training_data":True}

def _db_info(c,task,initialize=False):
    feats,algos=contract(task)
    expected={"tache": "anomalies" if task=="anomaly" else task,"features":dump(feats),"algos":dump(algos)}
    current=dict(c.execute("SELECT cle,valeur FROM info"))
    if not current and initialize:
        if c.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]: raise ValueError("Existing rows without metadata contract; refusing to infer schema")
        c.executemany("INSERT INTO info VALUES (?,?)",expected.items())
    else:
        if not {"features","algos"}<=set(current): raise ValueError("Unrecognized MetaDB; missing ANN feature or algorithm contract")
        if set(json.loads(current["features"]))!=set(feats) or set(json.loads(current["algos"]))!=set(algos):
            raise ValueError("Existing database schema is not compatible with the original ANN")
    return feats,algos

def _insert(c,ident,group,meta,scores):
    """Idempotent and non-destructive; mismatching data must be reviewed."""
    m=dump(meta) if meta is not None else None
    old=c.execute("SELECT groupe,meta FROM datasets WHERE id=?",(ident,)).fetchone()
    if old:
        if old["groupe"]!=group or (old["meta"] is not None and meta is not None and json.loads(old["meta"])!=meta):
            raise ValueError(f"Conflicting dataset ID: {ident}")
        if old["meta"] is None and m is not None: c.execute("UPDATE datasets SET meta=? WHERE id=?",(m,ident))
    else: c.execute("INSERT INTO datasets(id,groupe,meta) VALUES (?,?,?)",(ident,group,m))
    for a,s in scores.items():
        prev=c.execute("SELECT score FROM scores_initiaux WHERE dataset_id=? AND algo=?",(ident,a)).fetchone()
        if prev and not math.isclose(prev[0],s,rel_tol=1e-12,abs_tol=1e-12): raise ValueError(f"Conflicting previous score: {ident}, {a}")
        if prev is None: c.execute("INSERT INTO scores_initiaux VALUES (?,?,?)",(ident,a,s))
    return old is None

def import_old(task,csv=None,*,destination=None,regression_dir=None):
    """Import the original CSV into its SQLite MetaDB, preserving existing rows."""
    task=task_name(task); csv=Path(csv or ROOT/"data"/CSV[task])
    destination=Path(destination or db_path(task))
    d=pd.read_csv(csv)
    if d.empty: raise ValueError("Original training table is empty")
    feats,algos=contract(task)
    entries=[]
    if task=="anomaly":
        for _,r in d.iterrows():
            ident=f"{r['dataset']}_rep{r['rep']}"
            scores=validate_scores(task,{a:r[f"ap_{a}"] for a in algos},complete=True)
            meta=valid_meta(task,{f:r[f] for f in feats})
            entries.append((ident,str(r["parent"]),meta,scores))
    else:
        if task=="regression":
            d=d[d["source"]=="PMLB_augmented"].copy()
            d["dataset_id"]=d["dataset_id"].str.replace("regression_pmlb_","",regex=False)
            d["algorithm_label"]=d["algorithm_label"].replace("Ridge Regression","Lasso")
        for ident,g in d.groupby("dataset_id",sort=True):
            if g["algorithm_label"].duplicated().any(): raise ValueError(f"Duplicate algorithm rows in old dataset {ident}")
            scores=validate_scores(task,dict(zip(g["algorithm_label"],g["score"])))
            if task=="classification" and set(scores)!=set(algos): continue  # original notebook drops incomplete rows
            first=g.iloc[0]
            group=str(first.get("split_group",ident)) if task=="regression" else str(ident)
            if task=="regression":
                path=Path(regression_dir or ROOT/"data"/"regression_aug")/f"{ident}.csv"
                if path.is_file():
                    raw=pd.read_csv(path)
                    X,y=split_input(raw,task,target="target")
                    meta=valid_meta(task,extract(task,X,y))
                else: meta=None # retained as incomplete legacy row, not fabricated
            else:
                vals={f:first[f] for f in feats}
                if task=="classification": vals={f:0 if pd.isna(v) else v for f,v in vals.items()}
                meta=valid_meta(task,vals)
                if task=="clustering":
                    # Match the legacy feedback database group identifier.
                    group="|".join(str(first[f]) for f in feats)
            entries.append((str(ident),group,meta,scores))
    if not entries: raise ValueError("No valid original datasets found")
    with connect(destination,BASE_SCHEMA) as c:
        c.execute("BEGIN IMMEDIATE")
        _db_info(c,task,initialize=True)
        inserted=sum(_insert(c,*e) for e in entries)
    return {"task":task,"destination":str(destination),"original_datasets":len(entries),
            "newly_imported":inserted,"missing_meta":sum(e[2] is None for e in entries)}

def promote(ident,*,destination=None,reviewed=False,staging=STAGING):
    """Append verified complete measured results to an existing compatible MetaDB."""
    if not reviewed: raise ValueError("Explicit review confirmation required: verify real metrics, comparable protocol, candidate implementations, and dataset family")
    with connect(staging,SCHEMA) as stage:
        r=read_submission(stage,ident)
        task=r["task"]; meta=valid_meta(task,json.loads(r["meta"]))
        scores=validate_scores(task,json.loads(r["scores"]),complete=True)
        protocol=r["protocol"]
        if not protocol: raise ValueError("Missing evaluation protocol")
        dest=Path(destination or db_path(task)).resolve()
        if dest==Path(staging).resolve(): raise ValueError("Staging and training database must be separate")
        with connect(dest,must_exist=True) as c:
            c.execute("BEGIN IMMEDIATE")
            _db_info(c,task)
            if not c.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]: raise ValueError("Import or restore the original MetaDB first")
            c.execute("""CREATE TABLE IF NOT EXISTS hybrid_provenance(dataset_id TEXT PRIMARY KEY REFERENCES datasets(id),
                    source_hash TEXT NOT NULL,protocol TEXT NOT NULL,submission_id TEXT NOT NULL,reviewed_at TEXT NOT NULL)""")
            merged_id="feedback_"+r["dataset_hash"]
            old=c.execute("SELECT source_hash,protocol,submission_id FROM hybrid_provenance WHERE dataset_id=?",(merged_id,)).fetchone()
            if old and tuple(old)!=(r["dataset_hash"],protocol,ident): raise ValueError("Conflicting provenance")
            inserted=_insert(c,merged_id,r["family"],meta,scores)
            c.execute("INSERT OR IGNORE INTO hybrid_provenance VALUES(?,?,?,?,?)",
                      (merged_id,r["dataset_hash"],protocol,ident,now()))
        # Idempotent recovery if interrupted after destination commit.
        stage.execute("INSERT OR IGNORE INTO promotions VALUES(?,?,?)",(ident,str(dest),now()))
    return {"submission_id":ident,"destination":str(dest),"dataset_id":merged_id,"inserted":inserted,
            "measured_scores":len(scores),"used_for_training":False,"ready_for_future_training":True}

def export_metadb(task,output,*,destination=None):
    """Export merged dataset-level wide table; incomplete legacy rows remain identifiable."""
    task=task_name(task); feats,algos=contract(task)
    rows=[]
    with connect(destination or db_path(task),must_exist=True) as c:
        _db_info(c,task)
        for r in c.execute("SELECT * FROM datasets ORDER BY id"):
            m=json.loads(r["meta"]) if r["meta"] else {}
            sc=dict(c.execute("SELECT algo,score FROM scores_initiaux WHERE dataset_id=?",(r["id"],)))
            rows.append({"dataset_id":r["id"],"split_group":r["groupe"],"metric":METRIC[task],
                         "training_ready":bool(m) and set(sc)==set(algos),
                         **{f:m.get(f) for f in feats},**{f"score_{a}":sc.get(a) for a in algos}})
    with Path(output).open("x",encoding="utf-8",newline="") as f:
        pd.DataFrame(rows,columns=["dataset_id","split_group","metric","training_ready",*feats,*[f"score_{a}" for a in algos]]).to_csv(f,index=False)
    return {"output":str(output),"datasets":len(rows),"training_ready":sum(r["training_ready"] for r in rows)}

def list_submissions(staging=STAGING):
    with connect(staging,SCHEMA) as c:
        return [{"id":r["id"],"task":r["task"],"rating":r["rating"],"scores":json.loads(r["scores"]),"protocol":r["protocol"],
                 "family":r["family"],"promoted_to":[p[0] for p in c.execute("SELECT destination FROM promotions WHERE submission_id=?",(r["id"],))]}
                for r in c.execute("SELECT * FROM submissions ORDER BY created")]
