"""Local browser UI for MLModelAdvisor Hybrid. No additional Python packages."""
from __future__ import annotations
import argparse
import base64
import binascii
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
import webbrowser
import threading

import pandas as pd
from symbolic_expert_system import advise_dataframe, advise_profile
from symbolic_expert_system.catalog import TASKS, ANN_IDS, METRICS, task_name, algorithm_names
from symbolic_expert_system.ann_adapter import feature_contract
from symbolic_expert_system import feedback as F

ROOT=Path(__file__).resolve().parent
WEB=ROOT/"web"
MAX_CSV=25*1024*1024
MAX_REQUEST=36*1024*1024
STATIC={"/":("index.html","text/html; charset=utf-8"),"/app.css":("app.css","text/css; charset=utf-8"),
        "/app.js":("app.js","application/javascript; charset=utf-8")}
def unpack_file(d):
    file=d.get("csv")
    if not isinstance(file,str) or not file:raise ValueError("Choose a CSV file first.")
    try:raw=base64.b64decode(file,validate=True)
    except (ValueError,binascii.Error):raise ValueError("The uploaded file could not be decoded.")
    if not raw or len(raw)>MAX_CSV:raise ValueError("CSV must be nonempty and no larger than 25 MB in the GUI. Use the CLI for larger datasets.")
    return raw
def read_frame(raw,nrows=None):
    try:
        return pd.read_csv(io.BytesIO(raw),nrows=nrows)
    except (UnicodeDecodeError,pd.errors.ParserError,pd.errors.EmptyDataError) as exc:
        raise ValueError("Could not read CSV. Use a UTF-8 comma-separated file with a header.") from exc
def preferences(d):
    vals=d.get("preferences",{})
    allowed={"relationship","cluster_geometry","anomaly_pattern","runtime_budget","prefer_interpretable","allow_preprocessing"}
    if not isinstance(vals,dict) or set(vals)-allowed:raise ValueError("Unknown recommendation preference.")
    return vals
def options(d):
    mode=d.get("mode","hybrid")
    weight=float(d.get("weight",0.35))
    exclude=d.get("exclude",[])
    if mode not in ("symbolic","ann","hybrid") or not 0<=weight<=1 or not isinstance(exclude,list):
        raise ValueError("Invalid mode, weight, or excluded algorithms.")
    return dict(mode=mode,symbolic_weight=weight,exclude=exclude,strict_ann=bool(d.get("strict",False)))
def input_info(d):
    t=task_name(d.get("task"))
    kwargs={"target":d.get("target") or None,"label":d.get("label") or None,"k":d.get("k")}
    if kwargs["k"] is not None:kwargs["k"]=int(kwargs["k"])
    return t,kwargs
def recommend(d,raw=None):
    t,kw=input_info(d)
    if d.get("input")=="manual":
        if not isinstance(d.get("profile"),dict):raise ValueError("Enter a manual dataset profile.")
        if d.get("mode")!="symbolic":raise ValueError("Manual input supports symbolic mode; upload a CSV to use the ANN.")
        profile={**d["profile"],**preferences(d)}
        return advise_profile(profile,task=t,**options(d))
    raw=raw if raw is not None else unpack_file(d)
    return advise_dataframe(read_frame(raw),t,**kw,**options(d),**preferences(d))
def status():
    info=[]
    for task in TASKS:
        p=F.db_path(task)
        entry={"task":task,"model":ANN_IDS[task].upper(),"database":p.name,"exists":p.is_file(),
               "datasets":None,"with_meta":None,"scores":None,"errors":[], "algorithms":len(TASKS[task]),
               "metric":F.METRIC[task]}
        if p.is_file():
            try:
                with sqlite3.connect(p.as_uri()+"?mode=ro",uri=True) as c:
                    entry["datasets"]=c.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
                    entry["with_meta"]=c.execute("SELECT COUNT(meta) FROM datasets").fetchone()[0]
                    entry["scores"]=c.execute("SELECT COUNT(*) FROM scores_initiaux").fetchone()[0]
                    F._db_info(c,task)
            except Exception as exc:entry["errors"].append(str(exc))
        info.append(entry)
    return info
def stage(d):
    if d.get("consent") is not True:raise ValueError("You must explicitly consent to metadata retention.")
    raw=unpack_file(d); t,kw=input_info(d)
    if d.get("input")!="csv":raise ValueError("Feedback for the MetaDB requires an uploaded CSV.")
    family=str(d.get("family") or "").strip() or None
    rec=recommend(d,raw)
    if rec.get("status")!="ok":raise ValueError("The recommendation must succeed before feedback can be retained.")
    with tempfile.TemporaryDirectory(prefix="mladvisor_") as temp:
        p=Path(temp)/"dataset.csv";p.write_bytes(raw)
        out=F.collect(p,t,**kw,family=family,consent=True,recommendation=rec,staging=F.STAGING)
    rating=d.get("rating");comment=d.get("comment")
    if rating is not None or comment:
        F.record(out["submission_id"],rating=rating,comment=comment or None,staging=F.STAGING)
    return out

class Handler(BaseHTTPRequestHandler):
    server_version="MLModelAdvisor"
    def _allowed(self):
        host=self.headers.get("Host","")
        return host in {f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}"}
    def _origin_ok(self):
        origin=self.headers.get("Origin")
        return origin is None or origin in {f"http://localhost:{self.server.server_port}",f"http://127.0.0.1:{self.server.server_port}"}
    def send_bytes(self,body,content_type,status=200,filename=None):
        self.send_response(status)
        self.send_header("Content-Type",content_type)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        if filename:self.send_header("Content-Disposition",f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)
    def send_json(self,obj,status=200):
        self.send_bytes(json.dumps(obj,ensure_ascii=False,allow_nan=False).encode(),"application/json; charset=utf-8",status)
    def fail(self,exc):
        if isinstance(exc,(ValueError,KeyError,TypeError,FileNotFoundError,RuntimeError,sqlite3.Error,ImportError,OverflowError)):
            self.send_json({"error":str(exc)},400)
        else:
            traceback.print_exc();self.send_json({"error":"Unexpected error. See the Python terminal for details."},500)
    def do_GET(self):
        if not self._allowed():return self.send_json({"error":"Use the displayed local URL."},403)
        url=urlsplit(self.path)
        try:
            if url.path in STATIC:
                name,ctype=STATIC[url.path];return self.send_bytes((WEB/name).read_bytes(),ctype)
            if url.path=="/api/catalog":
                return self.send_json({t:{"model":ANN_IDS[t].upper(),"metric":METRICS[t],"algorithms":list(algorithm_names(t))} for t in TASKS})
            if url.path=="/api/status":return self.send_json(status())
            if url.path=="/api/feedback":return self.send_json(F.list_submissions(F.STAGING) if F.STAGING.is_file() else [])
            if url.path=="/api/export":
                task=task_name(parse_qs(url.query).get("task",[""])[0])
                if not F.db_path(task).is_file():raise ValueError("Restore your original database first.")
                with tempfile.TemporaryDirectory(prefix="mladvisor_export_") as tmp:
                    p=Path(tmp)/"export.csv";F.export_metadb(task,p)
                    body=p.read_bytes()
                return self.send_bytes(body,"text/csv; charset=utf-8",filename=f"{task}_metadb_merged.csv")
            return self.send_json({"error":"Not found"},404)
        except Exception as exc:self.fail(exc)
    def do_POST(self):
        if not self._allowed() or not self._origin_ok():return self.send_json({"error":"This request is not from the local app."},403)
        try:
            if self.headers.get("Content-Type","").split(";")[0]!="application/json":
                raise ValueError("Expected a JSON request")
            size=int(self.headers.get("Content-Length","0"))
            if not 0<size<=MAX_REQUEST:raise ValueError("Request is empty or too large.")
            d=json.loads(self.rfile.read(size))
            if not isinstance(d,dict):raise ValueError("Invalid request")
            path=urlsplit(self.path).path
            if path=="/api/columns":
                frame=read_frame(unpack_file(d),nrows=0)
                out={"columns":[str(c) for c in frame.columns]}
            elif path=="/api/recommend":out=recommend(d)
            elif path=="/api/feedback/stage":out=stage(d)
            elif path=="/api/feedback/record":
                out=F.record(str(d["id"]),scores=d.get("scores") or {},protocol=d.get("protocol"),
                             rating=d.get("rating"),comment=d.get("comment"),staging=F.STAGING)
            elif path=="/api/feedback/merge":out=F.promote(str(d["id"]),reviewed=d.get("reviewed") is True,staging=F.STAGING)
            else:return self.send_json({"error":"Not found"},404)
            self.send_json(out)
        except Exception as exc:self.fail(exc)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--no-browser",action="store_true")
    a=p.parse_args()
    if not 1024<=a.port<=65535:p.error("Choose port 1024–65535")
    server=ThreadingHTTPServer(("127.0.0.1",a.port),Handler)
    url=f"http://127.0.0.1:{a.port}"
    print(f"MLModelAdvisor is running at {url}\nPress Ctrl+C here to stop it.")
    if not a.no_browser:threading.Timer(.4,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:print("\nStopped.")
    finally:server.server_close()
if __name__=="__main__":main()
