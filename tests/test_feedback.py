import tempfile,unittest,sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from symbolic_expert_system import feedback as F
from symbolic_expert_system.catalog import algorithm_names

class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.stage=self.root/"stage.sqlite"
        self.rng=np.random.default_rng(42)
    def tearDown(self): self.tmp.cleanup()
    def fixture(self,task):
        X=self.rng.normal(size=(60,3))
        d=pd.DataFrame(X,columns=["a","b","c"])
        kwargs={}
        if task=="classification":d["target"]=(X[:,0]>0).astype(int);kwargs["target"]="target"
        if task=="regression":d["target"]=X[:,0]*2+X[:,1];kwargs["target"]="target"
        if task=="clustering":d["ref"]=(X[:,0]>0).astype(int);kwargs.update(label="ref",k=2)
        if task=="anomaly":d["ref"]=(np.abs(X[:,0])>1).astype(int);kwargs["label"]="ref"
        p=self.root/f"{task}.csv";d.to_csv(p,index=False)
        return p,kwargs
    def stage_task(self,task):
        p,kw=self.fixture(task)
        return F.collect(p,task,staging=self.stage,consent=True,family=f"family_{task}",**kw)
    def scores(self,task):
        return {a:(i+1)/10 for i,a in enumerate(algorithm_names(task))}
    def baseline(self,task,meta):
        db=self.root/f"{task}.sqlite"
        with F.connect(db,F.BASE_SCHEMA) as c:
            F._db_info(c,task,initialize=True)
            F._insert(c,"baseline","base_family",meta,self.scores(task))
        return db
    def test_consent_and_rating(self):
        p,kw=self.fixture("classification")
        with self.assertRaises(ValueError):F.collect(p,"classification",staging=self.stage,**kw)
        self.assertFalse(self.stage.exists())
        r=F.collect(p,"classification",consent=True,staging=self.stage,**kw)
        e=F.record(r["submission_id"],rating=5,staging=self.stage)
        self.assertEqual(e["measured"],0)
        db=self.baseline("classification",r["meta_features"])
        with self.assertRaises(ValueError):F.promote(r["submission_id"],destination=db,reviewed=True,staging=self.stage)
        self.assertEqual(F.list_submissions(self.stage)[0]["rating"],5)
    def test_all_four_merge_and_export(self):
        for task in F.METRIC:
            with self.subTest(task=task):
                r=self.stage_task(task);ident=r["submission_id"]
                db=self.baseline(task,r["meta_features"])
                a=F.record(ident,scores=self.scores(task),protocol="same fixed evaluation with actual candidate implementations",staging=self.stage)
                self.assertTrue(a["ready_for_review"])
                with self.assertRaises(ValueError):F.promote(ident,destination=db,staging=self.stage)
                self.assertTrue(F.promote(ident,reviewed=True,destination=db,staging=self.stage)["inserted"])
                self.assertFalse(F.promote(ident,reviewed=True,destination=db,staging=self.stage)["inserted"])
                with F.connect(db) as c:
                    self.assertEqual(c.execute("SELECT COUNT(*) FROM datasets").fetchone()[0],2)
                    self.assertEqual(c.execute("SELECT COUNT(*) FROM scores_initiaux").fetchone()[0],2*len(algorithm_names(task)))
                out=self.root/f"{task}_merged.csv"
                self.assertEqual(F.export_metadb(task,out,destination=db)["training_ready"],2)
                self.assertEqual(len(pd.read_csv(out)),2)
    def test_partial_and_conflicting_protocol(self):
        task="classification";r=self.stage_task(task);ident=r["submission_id"]
        name=algorithm_names(task)[0]
        with self.assertRaises(ValueError):F.record(ident,scores={name:2},protocol="protocol",staging=self.stage)
        F.record(ident,scores={name:.8},protocol="protocol",staging=self.stage)
        with self.assertRaises(ValueError):F.record(ident,scores={name:.8},protocol="different",staging=self.stage)
        with self.assertRaises(ValueError):F.record(ident,scores={name:.9},protocol="protocol",staging=self.stage)
        db=self.baseline(task,r["meta_features"])
        with self.assertRaises(ValueError):F.promote(ident,reviewed=True,destination=db,staging=self.stage)
    def test_duplicate_submission(self):
        task="clustering";p,kw=self.fixture(task)
        r=F.collect(p,task,consent=True,staging=self.stage,**kw)
        r2=F.collect(p,task,consent=True,staging=self.stage,**kw)
        self.assertEqual(r["submission_id"],r2["submission_id"])
        self.assertEqual(len(F.list_submissions(self.stage)),1)
    def test_import_old_classification_and_regression(self):
        task="classification";r=self.stage_task(task)
        p=self.root/"old.csv";meta=r["meta_features"]
        pd.DataFrame([dict(dataset_id="old",algorithm_label=a,score=s,**meta) for a,s in self.scores(task).items()]).to_csv(p,index=False)
        db=self.root/"import.sqlite"
        self.assertEqual(F.import_old(task,p,destination=db)["newly_imported"],1)
        self.assertEqual(F.import_old(task,p,destination=db)["newly_imported"],0)
        task="regression";p=self.root/"reg_old.csv";db=self.root/"regimport.sqlite"
        pd.DataFrame([dict(dataset_id="regression_pmlb_old",algorithm_label=a,score=s,source="PMLB_augmented",split_group="old") for a,s in self.scores(task).items()]).to_csv(p,index=False)
        self.assertEqual(F.import_old(task,p,destination=db,regression_dir=self.root/"raw_regression")["missing_meta"],1)
    def test_import_old_clustering_and_anomaly(self):
        for task in ("clustering","anomaly"):
            r=self.stage_task(task);p=self.root/f"{task}_old.csv";db=self.root/f"{task}_import.sqlite"
            meta=r["meta_features"]
            if task=="clustering":
                rows=[dict(dataset_id="old",algorithm_label=a,score=s,**meta) for a,s in self.scores(task).items()]
            else:rows=[{"dataset":"old","parent":"old","rep":0,**meta,**{f"ap_{a}":s for a,s in self.scores(task).items()}}]
            pd.DataFrame(rows).to_csv(p,index=False)
            self.assertEqual(F.import_old(task,p,destination=db)["newly_imported"],1)
