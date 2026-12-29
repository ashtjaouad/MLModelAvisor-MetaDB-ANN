"""CLI: collect meta-features, record measured feedback, review and merge."""
import argparse,json,sqlite3
from pathlib import Path
from symbolic_expert_system import feedback as F

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging",type=Path,default=F.STAGING)
    s=p.add_subparsers(dest="command",required=True)
    c=s.add_parser("collect")
    c.add_argument("--task",required=True); c.add_argument("--csv",required=True,type=Path)
    c.add_argument("--target"); c.add_argument("--label"); c.add_argument("--k",type=int);c.add_argument("--family")
    c.add_argument("--consent",action="store_true")
    r=s.add_parser("record"); r.add_argument("id")
    r.add_argument("--score",action="append",default=[],help='Repeat "Algorithm=measured_score"')
    r.add_argument("--protocol"); r.add_argument("--rating",type=int);r.add_argument("--comment")
    i=s.add_parser("import-old");i.add_argument("--task",required=True);i.add_argument("--csv",type=Path)
    i.add_argument("--db",type=Path);i.add_argument("--regression-dir",type=Path)
    m=s.add_parser("merge");m.add_argument("id");m.add_argument("--db",type=Path);m.add_argument("--reviewed",action="store_true")
    e=s.add_parser("export");e.add_argument("--task",required=True);e.add_argument("--output",required=True,type=Path);e.add_argument("--db",type=Path)
    s.add_parser("list")
    a=p.parse_args()
    try:
        if a.command=="collect":
            out=F.collect(a.csv,a.task,target=a.target,label=a.label,k=a.k,family=a.family,consent=a.consent,staging=a.staging)
        elif a.command=="record":
            scores={}
            for item in a.score:
                name,sep,value=item.rpartition("=")
                if not sep or name in scores: raise ValueError("Use distinct Algorithm=score arguments")
                scores[name]=float(value)
            out=F.record(a.id,scores=scores,protocol=a.protocol,rating=a.rating,comment=a.comment,staging=a.staging)
        elif a.command=="import-old":out=F.import_old(a.task,a.csv,destination=a.db,regression_dir=a.regression_dir)
        elif a.command=="merge":out=F.promote(a.id,destination=a.db,reviewed=a.reviewed,staging=a.staging)
        elif a.command=="export":out=F.export_metadb(a.task,a.output,destination=a.db)
        else:out=F.list_submissions(a.staging)
        print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False))
    except (ValueError,KeyError,RuntimeError,OSError,sqlite3.Error,ImportError) as exc:
        p.exit(2,f"Error: {exc}\n")

if __name__=="__main__":main()
