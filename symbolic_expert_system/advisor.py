"""Public interface: symbolic-only, original ANN-only, or hybrid recommendation."""
import hashlib
import pickle, zipfile
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from .catalog import task_name,METRICS,algorithm_names
from .profile import from_dataframe,from_manual,split_input,Facts
from .engine import ExpertSystem
from .ann_features import extract
from .ann_adapter import predict_meta,ROOT

def _rank_values(scores,names):
    """Tie-aware normalized Borda ranks (equal scores share average rank)."""
    ordered=sorted(names,key=lambda a:-scores[a])
    if len(ordered)==1:return {ordered[0]:1.0}
    result={}; i=0
    while i<len(ordered):
        j=i+1
        while j<len(ordered) and abs(scores[ordered[i]]-scores[ordered[j]])<=1e-12:j+=1
        points=1-((i+j-1)/2)/(len(ordered)-1)
        for a in ordered[i:j]:result[a]=points
        i=j
    return result

def _recommend(facts,mode,meta_factory,symbolic_weight,exclude,strict_ann,root,knowledge_base,top):
    if mode not in ("symbolic","ann","hybrid"):raise ValueError("Choose symbolic, ann or hybrid mode")
    if not 0<=symbolic_weight<=1:raise ValueError("symbolic_weight must be in [0,1]")
    if not isinstance(top,int) or top<1:raise ValueError("top must be a positive integer")
    sym=ExpertSystem(knowledge_base).evaluate(facts,exclude)
    result={"task":facts.task,"metric":METRICS[facts.task],"requested_mode":mode,"used_mode":mode,
            "symbolic":sym,"ann":None,"ranking":[],"top":[],"warnings":list(sym["advice"]),
            "status":sym["status"],"symbolic_weight":symbolic_weight if mode=="hybrid" else None}
    # Input validity and explicit exclusions constrain every mode for safe comparisons.
    if sym["status"]!="ok":
        result["warnings"]+=sym["blocking_reasons"]
        return result
    names=[r["algorithm"] for r in sym["ranking"]]
    ann=None
    if mode!="symbolic":
        if meta_factory is None:
            error="Manual profile alone lacks the exact ANN meta-features; use CSV mode or pass a complete meta dict."
        else:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    ann=predict_meta(facts.task,meta_factory(),root=root)
                for w in caught:
                    message=str(w.message)
                    if "Trying to unpickle estimator" in message:
                        result["warnings"].append("Saved scikit-learn scaler version differs from runtime; numeric forward pass succeeded, but match original version for reproducibility.")
                    elif len(message)<=350 and ("covariance" in message.lower() or "precision loss" in message.lower()):
                        result["warnings"].append("Landmark warning: "+message)
                result["warnings"]=list(dict.fromkeys(result["warnings"]))
                error=None
            except (ValueError,RuntimeError,FileNotFoundError,ImportError,KeyError,TypeError,AttributeError,OSError,pickle.UnpicklingError,zipfile.BadZipFile,EOFError) as exc:
                error=str(exc)
        if error:
            result["ann_error"]=error
            if mode=="ann" or strict_ann:
                result["status"]="ann_unavailable"
                result["used_mode"]=None
                result["warnings"].append("ANN unavailable: "+error)
                return result
            result["used_mode"]="symbolic"
            result["warnings"].append("Hybrid fallback to symbolic only: "+error)
    result["ann"]=ann
    symbol_scores=sym["scores"]
    sr=_rank_values(symbol_scores,names)
    ar=_rank_values(ann["scores"],names) if ann is not None else {}
    effective=result["used_mode"]
    if effective=="hybrid":
        combined={a:symbolic_weight*sr[a]+(1-symbolic_weight)*ar[a] for a in names}
    elif effective=="ann":
        combined={a:ann["scores"][a] for a in names}
    else:combined={a:symbol_scores[a] for a in names}
    order=algorithm_names(facts.task)
    rows={r["algorithm"]:r for r in sym["ranking"]}
    ranking=sorted(names,key=lambda a:(-combined[a],order.index(a)))
    result["ranking"]=[{"algorithm":a,"rank":i+1,"score":float(combined[a]),
        "symbolic_points":symbol_scores[a],"symbolic_rank_score":sr[a],
        "ann_score":ann["scores"][a] if ann else None,"ann_rank_score":ar.get(a),
        "rule_trace":rows[a]["rules"],"description":rows[a]["description"],
        "preparation":rows[a]["preparation"]} for i,a in enumerate(ranking)]
    result["top"]=ranking[:top]; result["score_type"]={"symbolic":"heuristic points","ann":"original ANN ranking score","hybrid":"weighted tie-aware rank score"}[effective]
    # Expose ties rather than suggesting certainty.
    first=set(a for a in ranking if abs(combined[a]-combined[ranking[0]])<1e-12)
    result["tied_first"]=sorted(first,key=order.index)
    if len(first)>1:
        result["warnings"].append("Several candidates tie for first place; the displayed order is a deterministic tie-break, not a measured difference.")
    result["warnings"].append("Recommendations are candidate rankings, not measured model performance. Validate on your own data.")
    return result

def advise_profile(profile,task=None,*,mode="symbolic",meta=None,symbolic_weight=.35,exclude=(),
                   strict_ann=False,root=ROOT,knowledge_base=None,top=3):
    if isinstance(profile,Facts):
        facts=profile
        if task is not None and task_name(task)!=facts.task:raise ValueError("Conflicting task")
    else:
        profile=dict(profile);facts=from_manual(task or profile.get("task"),profile)
    return _recommend(facts,mode,None if meta is None else lambda:meta,symbolic_weight,exclude,strict_ann,root,knowledge_base,top)

def advise_dataframe(data,task,*,target=None,label=None,k=None,mode="hybrid",symbolic_weight=.35,
                     exclude=(),strict_ann=False,root=ROOT,knowledge_base=None,top=3,**preferences):
    task=task_name(task)
    # Reset positions to prevent duplicate index surprises in regression probes.
    data=data.reset_index(drop=True)
    facts=from_dataframe(data,task,target,label,k,**preferences)
    X,y=split_input(data,task,target,label)
    return _recommend(facts,mode,lambda:extract(task,X,y,k),symbolic_weight,exclude,strict_ann,root,knowledge_base,top)

def advise_csv(path,task,**kwargs):
    path=Path(path)
    if not path.is_file():raise FileNotFoundError(path)
    result=advise_dataframe(pd.read_csv(path),task,**kwargs)
    # Read-only fingerprint of source file, no raw input persisted.
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    result["dataset_sha256"]=h.hexdigest()
    return result
