"""Deterministic production-rule evaluation, explicit constraints and explainable ranking."""
import json
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
from operator import eq,ne,lt,le,gt,ge
from .catalog import TASKS,algorithm_names
from .profile import Facts,preparation

OPS={"eq":eq,"ne":ne,"lt":lt,"le":le,"gt":gt,"ge":ge}

@dataclass(frozen=True)
class Rule:
    id: str
    task: str
    when: tuple
    effects: dict
    reason: str

    def matches(self,facts):
        for c in self.when:
            value=facts.get(c["fact"])
            if value is None or not OPS[c["op"]](value,c["value"]):
                return False
        return True

class ExpertSystem:
    def __init__(self,knowledge_base=None):
        path=Path(knowledge_base) if knowledge_base else Path(__file__).with_name("knowledge_base.json")
        obj=json.loads(path.read_text(encoding="utf-8"))
        if obj.get("schema_version")!=1: raise ValueError("Unsupported knowledge base schema")
        self.rules=[]
        allowed=set(Facts("classification",2,1).context())
        ids=set()
        for r in obj["rules"]:
            if r["id"] in ids: raise ValueError("Duplicate rule ID")
            ids.add(r["id"])
            if r["task"] not in TASKS or not r["when"] or not r["effects"] or not r["reason"]:
                raise ValueError(f"Invalid rule: {r['id']}")
            for c in r["when"]:
                if c["fact"] not in allowed or c["op"] not in OPS: raise ValueError(f"Invalid rule condition: {c}")
            for a,w in r["effects"].items():
                if a not in algorithm_names(r["task"]) or type(w) is not int or abs(w)>10:
                    raise ValueError(f"Invalid algorithm effect in {r['id']}: {a}")
            self.rules.append(Rule(r["id"],r["task"],tuple(r["when"]),r["effects"],r["reason"]))

    def evaluate(self,facts,exclude=()):
        names=algorithm_names(facts.task)
        unknown=set(exclude)-set(names)
        if unknown: raise ValueError(f"Unknown exclusions for this task: {sorted(unknown)}")
        blocks=[]
        if facts.constant_fraction==1:
            blocks.append("All predictors are constant or entirely missing: no informative dataset structure.")
        if not facts.allow_preprocessing and any(x is not None and x>0 for x in (facts.missing_fraction,facts.nonfinite_fraction)):
            blocks.append("Missing/infinite values exist, but preprocessing was forbidden. Resolve data quality first.")
        if not facts.allow_preprocessing and facts.task in ("regression","clustering","anomaly") and facts.numeric_fraction is not None and facts.numeric_fraction<1:
            blocks.append("Numeric-compatible input is required by this advisor's pipeline; categorical encoding was forbidden.")
        if facts.task=="clustering" and facts.n_clusters is None:
            blocks.append("Specify a desired cluster count k; all current ANN2 candidates use the configured reference k.")
        if facts.task=="classification" and facts.class_count is None:
            blocks.append("Provide the number of target classes (or use automatic CSV mode).")
        scores=dict.fromkeys(names,0)
        traces=defaultdict(list); fired=[]
        context=facts.context()
        for rule in self.rules:
            if rule.task!=facts.task or not rule.matches(context): continue
            fired.append({"id":rule.id,"reason":rule.reason,"facts":[{"fact":c["fact"],"observed":context[c["fact"]],"op":c["op"],"threshold":c["value"]} for c in rule.when]})
            for a,delta in rule.effects.items():
                scores[a]+=delta
                traces[a].append({"rule_id":rule.id,"delta":delta,"reason":rule.reason})
        excluded={a:"Explicit user exclusion" for a in exclude}
        if blocks:
            excluded.update({a:"Input constraints not satisfied" for a in names if a not in excluded})
        ranked=sorted((a for a in names if a not in excluded),key=lambda a:(-scores[a],names.index(a)))
        catalog={a.name:a for a in TASKS[facts.task]}
        warnings=preparation(facts)
        if facts.numeric_fraction is None or facts.missing_fraction is None:
            warnings.append("Some profile facts are unknown; unmatched rules were skipped rather than assuming values.")
        if ranked and len({scores[a] for a in ranked})==1:
            warnings.append("The symbolic evidence does not distinguish eligible algorithms; ranking order is only a deterministic tie-break.")
        return {"task":facts.task,"status":"blocked" if blocks else ("no_candidates" if not ranked else "ok"),
                "facts":context,"scores":scores,"ranking":[{"algorithm":a,"points":scores[a],"rules":traces[a],
                "description":catalog[a].description,"preparation":catalog[a].preparation} for a in ranked],
                "excluded":excluded,"blocking_reasons":blocks,"fired_rules":fired,"advice":warnings,
                "score_type":"Expert heuristic points (not probabilities or performance estimates)"}
