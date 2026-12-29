"""CLI for symbolic-only, native ANN-only and hybrid MLModelAdvisor."""
import argparse,json,sys
from pathlib import Path
from symbolic_expert_system import advise_csv,advise_profile
from symbolic_expert_system.catalog import TASKS,algorithm_names
from symbolic_expert_system.ann_adapter import feature_contract

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    info=sub.add_parser("contract",help="Inspect the original model input/output labels")
    info.add_argument("task")
    r=sub.add_parser("recommend",help="Rank candidate algorithms and explain rules")
    r.add_argument("--task",required=True,help="classification/regression/clustering/anomaly")
    inputs=r.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--csv",type=Path,help="Your real dataset (automatic meta-features)")
    inputs.add_argument("--profile",type=Path,help="Manual JSON profile (no dataset necessary)")
    inputs.add_argument("--manual",action="store_true",help="Interactive manual profile")
    r.add_argument("--target",help="Required target column for classification/regression CSV")
    r.add_argument("--label",help="Optional ground-truth column to exclude for unsupervised CSV")
    r.add_argument("--k",type=int,help="Required clustering count")
    r.add_argument("--mode",choices=["symbolic","ann","hybrid"],default=None)
    r.add_argument("--meta",type=Path,help="Exact ANN meta JSON with manual profile")
    r.add_argument("--relationship",choices=["unknown","linear","smooth","nonlinear"],default=None)
    r.add_argument("--geometry",choices=["unknown","compact","elliptical","nonconvex"],default=None)
    r.add_argument("--anomaly-pattern",choices=["unknown","global","local","boundary","elliptical"],default=None)
    r.add_argument("--budget",choices=["normal","tight"],default=None)
    r.add_argument("--interpretable",action="store_true")
    r.add_argument("--no-preprocessing",action="store_true")
    r.add_argument("--exclude",action="append",default=[],help="Exact algorithm name, repeat as needed")
    r.add_argument("--weight",type=float,default=.35,help="Symbolic fraction of hybrid rank (default .35; not empirically calibrated)")
    r.add_argument("--strict-ann",action="store_true",help="Don't allow symbolic fallback")
    r.add_argument("--top",type=int,default=3)
    r.add_argument("--knowledge-base",type=Path)
    r.add_argument("--json",action="store_true",help="Print complete result JSON")
    r.add_argument("--output",type=Path,help="Save complete result (meta-features, not raw data)")
    r.add_argument("--ask-feedback",action="store_true",help="After recommending from a CSV, ask for consent and satisfaction rating")
    r.add_argument("--family",help="Dataset family ID for feedback grouping (related variants should share the same ID)")
    a=p.parse_args(argv)
    try:
        if a.command=="contract":
            print(json.dumps(feature_contract(a.task),indent=2));return 0
        if a.ask_feedback and (not a.csv or a.json):
            raise ValueError("--ask-feedback requires interactive CSV mode (without --json)")
        options=dict(mode=a.mode or ("hybrid" if a.csv else "symbolic"),symbolic_weight=a.weight,
                     exclude=a.exclude,strict_ann=a.strict_ann,top=a.top,knowledge_base=a.knowledge_base)
        preferences={}
        for key,val in [("relationship",a.relationship),("cluster_geometry",a.geometry),
                        ("anomaly_pattern",a.anomaly_pattern),("runtime_budget",a.budget)]:
            if val is not None:preferences[key]=val
        if a.interpretable:preferences["prefer_interpretable"]=True
        if a.no_preprocessing:preferences["allow_preprocessing"]=False
        if a.csv:
            if a.meta:raise ValueError("--meta is for manual profiles, not automatic CSV mode")
            result=advise_csv(a.csv,a.task,target=a.target,label=a.label,k=a.k,**options,**preferences)
        else:
            if a.target or a.label:raise ValueError("--target/--label are only for CSV mode")
            profile=manual_questions(a.task) if a.manual else json.loads(a.profile.read_text())
            if a.k is not None:profile["n_clusters"]=a.k
            profile.update(preferences)
            meta=json.loads(a.meta.read_text()) if a.meta else None
            result=advise_profile(profile,task=a.task,meta=meta,**options)
        if a.output:
            # Never silently overwrite an existing result/source file.
            with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        if a.json:
            print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
        else:
            show(result)
        if a.ask_feedback and result["status"]=="ok":
            from symbolic_expert_system.feedback import collect, record
            try:
                answer=input("\nSave meta-features and a satisfaction rating for future feedback? Raw data is not copied. [y/N]: ").strip().lower()
                if answer=="y":
                    rating=input("How suitable was the recommendation? [1..5, blank to skip]: ").strip()
                    if rating and (not rating.isdigit() or not 1<=int(rating)<=5):
                        raise ValueError("Rating must be 1..5")
                    f=collect(a.csv,a.task,target=a.target,label=a.label,k=a.k,family=a.family,consent=True,recommendation=result)
                    if rating:record(f["submission_id"],rating=int(rating))
                    print("Feedback staged:",f["submission_id"])
                    print("A rating is not a training label. Record actual evaluation scores later with feedback.py record.")
                else:print("No feedback stored.")
            except (ValueError,RuntimeError,OSError,EOFError) as exc:
                print("Feedback not completed:",exc,file=sys.stderr)
        return 0 if result["status"]=="ok" else 2
    except (ValueError,RuntimeError,FileNotFoundError,FileExistsError,KeyError,TypeError,ImportError,EOFError) as e:
        p.exit(2,f"Error: {e}\n")

def manual_questions(task):
    from symbolic_expert_system.catalog import task_name
    task=task_name(task)
    print("Manual profile. Leave optional answers blank if unknown. No CSV or training data is needed.")
    d={"n_samples":int(input("Number of observations: ")),"n_features":int(input("Number of predictors (excluding target): "))}
    for name,prompt,fn in [("numeric_fraction","Fraction numeric [0..1] (blank if unknown): ",float),
                            ("missing_fraction","Fraction missing [0..1] (blank if unknown): ",float)]:
        val=input(prompt).strip()
        if val:d[name]=fn(val)
    if task=="classification":
        d["class_count"]=int(input("Number of classes: "))
        val=input("Smallest class fraction [0..1] (optional): ").strip()
        if val:d["minority_fraction"]=float(val)
    elif task=="clustering":d["n_clusters"]=int(input("Desired number of clusters: "))
    key,opts={"classification":("relationship","linear/nonlinear/unknown"),
              "regression":("relationship","linear/smooth/nonlinear/unknown"),
              "clustering":("cluster_geometry","compact/elliptical/nonconvex/unknown"),
              "anomaly":("anomaly_pattern","global/local/boundary/elliptical/unknown")}[task]
    d[key]=input(f"Known pattern [{opts}] (optional): ").strip() or "unknown"
    d["runtime_budget"]=input("Compute budget [normal/tight]: ").strip() or "normal"
    d["prefer_interpretable"]=input("Prefer interpretable models? [y/N]: ").strip().lower()=="y"
    return d

def show(r):
    print(f"\nMLModelAdvisor | {r['task']} | {r['used_mode'] or 'unavailable'}")
    print("Status:",r["status"],"| Evaluation metric:",r["metric"])
    if r["ranking"]:
        print("Rank   Algorithm                    Final      Rules   ANN")
        print("-"*67)
        for a in r["ranking"]:
            ann=f"{a['ann_score']:.4f}" if a["ann_score"] is not None else "-"
            print(f"{a['rank']:>4}   {a['algorithm']:<28} {a['score']:>8.4f} {a['symbolic_points']:>6}   {ann}")
        print("\nTop:",", ".join(r["top"]))
        for a in r["ranking"][:min(3,len(r["ranking"]))]:
            print(f"\n{a['algorithm']}: {a['description']}")
            for t in a["rule_trace"]:print(f"  {t['rule_id']} ({t['delta']:+d}): {t['reason']}")
            print("  Preparation:",a["preparation"])
    if r["symbolic"]["excluded"]:print("\nExcluded:",r["symbolic"]["excluded"])
    print("\nNotes:")
    for w in r["warnings"]:print("-",w)

if __name__=="__main__":raise SystemExit(main())
