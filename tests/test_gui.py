"""Local HTTP integration tests for the graphical add-on; no real dataset is modified."""
import base64, json, http.client, tempfile, threading, unittest
from pathlib import Path
from unittest.mock import patch
from http.server import ThreadingHTTPServer
import numpy as np
import pandas as pd
import gui
from symbolic_expert_system import feedback as F
from symbolic_expert_system.catalog import algorithm_names
from symbolic_expert_system.ann_features import extract

class GUITests(unittest.TestCase):
    def setUp(self):
        # Keep the test's input and databases in an isolated temporary folder.
        self.tmp=tempfile.TemporaryDirectory()
        root=Path(self.tmp.name)
        self.stage=root/"stage.sqlite"
        self.db=root/"ann3.sqlite"
        rng=np.random.default_rng(42)
        x=rng.normal(size=(60,3))
        frame=pd.DataFrame(x,columns=["a","b","c"]);frame["target"]=(x[:,0]>0).astype(int)
        self.csv=base64.b64encode(frame.to_csv(index=False).encode()).decode()
        with F.connect(self.db,F.BASE_SCHEMA) as c:
            F._db_info(c,"classification",initialize=True)
            F._insert(c,"baseline","base",extract("classification",frame.drop(columns="target"),frame["target"]),{a:.5 for a in algorithm_names("classification")})
        self.patches=[patch.object(F,"STAGING",self.stage),
                      patch.object(F,"db_path",side_effect=lambda task: self.db if task=="classification" else root/f"{task}.sqlite")]
        for p in self.patches:p.start()
        self.server=ThreadingHTTPServer(("127.0.0.1",0),gui.Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()
        for p in reversed(self.patches):p.stop()
        self.tmp.cleanup()
    def req(self,path,payload=None,origin=None):
        port=self.server.server_port
        c=http.client.HTTPConnection("127.0.0.1",port,timeout=15)
        if payload is None:c.request("GET",path)
        else:c.request("POST",path,json.dumps(payload),{"Content-Type":"application/json","Origin":origin or f"http://127.0.0.1:{port}"})
        r=c.getresponse();body=r.read();status=r.status;headers=dict(r.getheaders());c.close()
        if "application/json" in headers.get("Content-Type",""):body=json.loads(body)
        return status,body,headers
    def test_static_catalog_and_csp(self):
        for path in ("/","/app.css","/app.js","/api/catalog"):
            status,body,headers=self.req(path)
            self.assertEqual(status,200)
            self.assertIn("Content-Security-Policy",headers)
        self.assertEqual(set(body),{"classification","regression","clustering","anomaly"})
    def test_manual(self):
        d={"task":"classification","input":"manual","mode":"symbolic","profile":{"n_samples":1000,"n_features":20,"numeric_fraction":1,"missing_fraction":0,"class_count":2,"minority_fraction":.3},"preferences":{"relationship":"nonlinear","prefer_interpretable":True}}
        status,res,_=self.req("/api/recommend",d);self.assertEqual(status,200)
        self.assertEqual(res["top"][0],"C4.5 Decision Tree")
    def test_csv_hybrid(self):
        status,res,_=self.req("/api/columns",{"csv":self.csv});self.assertEqual(status,200)
        self.assertEqual(res["columns"],["a","b","c","target"])
        status,res,_=self.req("/api/recommend",{"input":"csv","csv":self.csv,"task":"classification","mode":"hybrid","target":"target"})
        self.assertEqual(status,200);self.assertEqual(res["used_mode"],"hybrid")
        self.assertEqual(len(res["ranking"]),6)
    def test_feedback_and_export(self):
        d={"input":"csv","csv":self.csv,"task":"classification","mode":"hybrid","target":"target","family":"new_example","rating":4}
        code,_,_=self.req("/api/feedback/stage",d);self.assertEqual(code,400)
        self.assertFalse(self.stage.exists())
        status,r,_=self.req("/api/feedback/stage",{**d,"consent":True});self.assertEqual(status,200);ident=r["submission_id"]
        status,r,_=self.req("/api/feedback");self.assertEqual(status,200);self.assertEqual(len(r),1)
        status,r,_=self.req("/api/feedback/record",{"id":ident,"scores":{a:.6 for a in algorithm_names("classification")},"protocol":"QA only"});self.assertTrue(r["ready_for_review"])
        self.assertEqual(self.req("/api/feedback/merge",{"id":ident,"reviewed":False})[0],400)
        status,r,_=self.req("/api/feedback/merge",{"id":ident,"reviewed":True});self.assertTrue(r["inserted"])
        status,r,_=self.req("/api/feedback/merge",{"id":ident,"reviewed":True});self.assertFalse(r["inserted"])
        status,r,_=self.req("/api/status");self.assertEqual(next(e["datasets"] for e in r if e["task"]=="classification"),2)
        status,r,h=self.req("/api/export?task=classification");self.assertEqual(status,200);self.assertIn("attachment",h["Content-Disposition"])
    def test_cross_origin_and_missing_target(self):
        self.assertEqual(self.req("/api/columns",{"csv":self.csv},origin="http://example.com")[0],403)
        self.assertEqual(self.req("/api/recommend",{"input":"csv","csv":self.csv,"task":"classification","mode":"hybrid"})[0],400)
