"""Tests use only generated in-memory fixtures; never train or modify original models."""
import json,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from symbolic_expert_system import advise_dataframe,advise_profile,ExpertSystem
from symbolic_expert_system.profile import from_dataframe,from_manual
from symbolic_expert_system.catalog import algorithm_names
from symbolic_expert_system.ann_adapter import feature_contract,predict_meta
from symbolic_expert_system.advisor import _rank_values

def sample(task):
    rng=np.random.default_rng(42)
    x=rng.normal(size=(96,4))
    d=pd.DataFrame(x,columns=list("abcd"))
    kw={}
    if task=="classification":
        d["target"]=(x[:,0]>0).astype(int)
        kw={"target":"target","relationship":"linear"}
    elif task=="regression":
        d["target"]=x[:,0]*2+x[:,1]+rng.normal(size=len(x))
        kw={"target":"target"}
    elif task=="clustering":kw={"k":3,"cluster_geometry":"compact"}
    return d,kw

class SymbolicTests(unittest.TestCase):
    def test_knowledge_base_contract(self):
        e=ExpertSystem();self.assertEqual(len(e.rules),40)
        self.assertEqual(len({r.id for r in e.rules}),40)
        self.assertEqual(set(x.task for x in e.rules),{"classification","regression","clustering","anomaly"})

    def test_manual_classification(self):
        r=advise_profile({"task":"classification","n_samples":400,"n_features":20,
            "class_count":2,"relationship":"linear","prefer_interpretable":True})
        self.assertEqual(r["used_mode"],"symbolic")
        self.assertIn("Logistic Regression",r["top"][:1])
        self.assertTrue(r["ranking"][0]["rule_trace"])
        self.assertIsNone(r["ann"])

    def test_manual_regression(self):
        r=advise_profile({"task":"regression","n_samples":5000,"n_features":10,"relationship":"linear"})
        self.assertEqual(r["top"][0],"Lasso")

    def test_manual_clustering_geometry(self):
        r=advise_profile({"task":"clustering","n_samples":200,"n_features":2,
            "n_clusters":3,"cluster_geometry":"nonconvex"})
        self.assertEqual(r["top"][0],"Spectral Clustering")

    def test_manual_anomaly_pattern(self):
        r=advise_profile({"task":"anomaly","n_samples":500,"n_features":8,"anomaly_pattern":"local"})
        self.assertEqual(r["top"][0],"LOF")

    def test_manual_unknown_facts_not_assumed(self):
        r=advise_profile({"task":"anomaly","n_samples":500,"n_features":10})
        self.assertEqual(len(r["tied_first"]),4)
        self.assertEqual(r["symbolic"]["fired_rules"],[])

    def test_exclude_names_and_no_candidates(self):
        f={"task":"anomaly","n_samples":500,"n_features":10,"anomaly_pattern":"local"}
        r=advise_profile(f,exclude=["LOF"])
        self.assertNotIn("LOF",r["top"])
        self.assertEqual(r["symbolic"]["excluded"]["LOF"],"Explicit user exclusion")
        with self.assertRaises(ValueError):advise_profile(f,exclude=["Not a candidate"])
        self.assertEqual(advise_profile(f,exclude=algorithm_names("anomaly"))["status"],"no_candidates")

    def test_clustering_needs_k(self):
        r=advise_profile({"task":"clustering","n_samples":100,"n_features":3})
        self.assertEqual(r["status"],"blocked");self.assertFalse(r["ranking"])
        with self.assertRaises(ValueError):advise_profile({"task":"clustering","n_samples":10,"n_features":3,"n_clusters":11})

    def test_invalid_data_preparation(self):
        r=advise_profile({"task":"regression","n_samples":100,"n_features":4,"missing_fraction":.2,
                          "allow_preprocessing":False})
        self.assertEqual(r["status"],"blocked")
        r=advise_dataframe(pd.DataFrame({"a":[1]*10,"b":[1]*10}),"anomaly",mode="symbolic")
        self.assertEqual(r["status"],"blocked")

    def test_validation_target(self):
        d,_=sample("classification")
        with self.assertRaises(ValueError):advise_dataframe(d,"classification",mode="symbolic")
        with self.assertRaises(ValueError):advise_dataframe(d,"classification",target="wrong",mode="symbolic")
        d["target"]=1
        with self.assertRaises(ValueError):advise_dataframe(d,"classification",target="target",mode="symbolic")

    def test_no_label_leakage(self):
        d,_=sample("anomaly")
        d["reference"]=[0]*80+[1]*16
        f=from_dataframe(d,"anomaly",label="reference")
        self.assertEqual(f.n_features,4)
        r=advise_dataframe(d,"anomaly",label="reference",mode="symbolic")
        self.assertEqual(r["symbolic"]["facts"]["n_features"],4)

    def test_automatic_profile_counts(self):
        d=pd.DataFrame({"a":[1,2,3,4],"b":["x","y",None,"x"],"target":[0,1,0,1]})
        f=from_dataframe(d,"classification",target="target")
        self.assertEqual(f.n_features,2);self.assertEqual(f.numeric_fraction,.5)
        self.assertEqual(f.missing_fraction,.125);self.assertEqual(f.class_count,2)

    def test_tie_aware_rank(self):
        self.assertEqual(_rank_values({"a":2,"b":2,"c":1},["a","b","c"]),{"a":.75,"b":.75,"c":0.0})
        self.assertEqual(_rank_values({"a":1,"b":1},["a","b"]),{"a":.5,"b":.5})

    def test_manual_hybrid_fallback_is_explicit(self):
        f={"task":"classification","n_samples":100,"n_features":5,"class_count":2}
        r=advise_profile(f,mode="hybrid")
        self.assertEqual(r["used_mode"],"symbolic");self.assertIn("ann_error",r)
        r=advise_profile(f,mode="hybrid",strict_ann=True)
        self.assertEqual(r["status"],"ann_unavailable")
        self.assertFalse(r["ranking"])

    def test_native_original_models_all_tasks(self):
        dims={"classification":7,"regression":12,"clustering":3,"anomaly":37}
        for t,num in dims.items():
            with self.subTest(task=t):
                c=feature_contract(t);self.assertEqual(len(c["features"]),num)
                d,kw=sample(t)
                r=advise_dataframe(d,t,mode="hybrid",strict_ann=True,**kw)
                self.assertEqual(r["status"],"ok",r.get("ann_error"))
                self.assertEqual(r["used_mode"],"hybrid")
                self.assertEqual(set(r["ann"]["scores"]),set(c["algorithms"]))
                self.assertTrue(all(np.isfinite(list(r["ann"]["scores"].values()))))
                self.assertEqual(len(r["ann"]["meta_features"]),num)
                # The original root models are used, not feedback/v1 copies.
                self.assertTrue(all(p.startswith("models/") for p in r["ann"]["model_files"]))
                self.assertEqual(len(r["top"]),3)

    def test_exact_ann_only_matches_adapter(self):
        d,kw=sample("classification");r=advise_dataframe(d,"classification",mode="ann",**kw)
        self.assertEqual(r["top"],r["ann"]["ranking"][:3])
        self.assertEqual(predict_meta("classification",r["ann"]["meta_features"])["scores"],r["ann"]["scores"])

    def test_hybrid_weights_and_exclusion(self):
        d,kw=sample("classification")
        base=advise_dataframe(d,"classification",mode="ann",**kw)
        h=advise_dataframe(d,"classification",mode="hybrid",symbolic_weight=0,**kw)
        self.assertEqual(base["top"],h["top"])
        h=advise_dataframe(d,"classification",mode="hybrid",symbolic_weight=1,exclude=["Logistic Regression"],**kw)
        self.assertNotIn("Logistic Regression",[a["algorithm"] for a in h["ranking"]])
        self.assertTrue(all(0<=a["score"]<=1 for a in h["ranking"]))

    def test_missing_ann_features_are_not_invented(self):
        with self.assertRaises(ValueError):predict_meta("regression",{"log_n":5})
        d,_=sample("regression");d["target"]=range(len(d));d["a"]="category"
        r=advise_dataframe(d,"regression",target="target",mode="hybrid")
        self.assertEqual(r["used_mode"],"symbolic");self.assertIsNone(r["ann"])

if __name__=="__main__":unittest.main(verbosity=2)
