"""Automatic CSV/DataFrame profiling and explicit manual facts; no model training."""
from dataclasses import dataclass, asdict, fields
from typing import Optional
import math
import numpy as np
import pandas as pd
from .catalog import task_name

@dataclass(frozen=True)
class Facts:
    task: str
    n_samples: int
    n_features: int
    # Unknown facts stay None, not zero or False.
    numeric_fraction: Optional[float]=None
    missing_fraction: Optional[float]=None
    nonfinite_fraction: Optional[float]=None
    constant_fraction: Optional[float]=None
    encoded_features: Optional[int]=None
    mean_abs_corr: Optional[float]=None
    median_abs_skew: Optional[float]=None
    max_target_corr: Optional[float]=None
    class_count: Optional[int]=None
    minority_fraction: Optional[float]=None
    n_clusters: Optional[int]=None
    relationship: str="unknown"
    cluster_geometry: str="unknown"
    anomaly_pattern: str="unknown"
    runtime_budget: str="normal"
    prefer_interpretable: bool=False
    allow_preprocessing: bool=True

    def __post_init__(self):
        object.__setattr__(self,"task",task_name(self.task))
        for name in ("n_samples","n_features","encoded_features","class_count","n_clusters"):
            x=getattr(self,name)
            if x is not None and (type(x) is not int or x<1):
                raise ValueError(f"{name} must be a positive integer")
        if self.n_samples<2: raise ValueError("At least two observations are required")
        for name in ("numeric_fraction","missing_fraction","nonfinite_fraction","constant_fraction","mean_abs_corr","max_target_corr","minority_fraction"):
            x=getattr(self,name)
            if x is not None and (isinstance(x,bool) or not math.isfinite(x) or not 0<=x<=1):
                raise ValueError(f"{name} must be between zero and one or omitted")
        if self.median_abs_skew is not None and (not math.isfinite(self.median_abs_skew) or self.median_abs_skew<0):
            raise ValueError("median_abs_skew must be nonnegative")
        if self.class_count is not None and not 2<=self.class_count<=self.n_samples:
            raise ValueError("class_count must be between 2 and n_samples")
        if self.n_clusters is not None and not 2<=self.n_clusters<=self.n_samples:
            raise ValueError("n_clusters must be between 2 and n_samples")
        if self.encoded_features is not None and self.encoded_features<self.n_features:
            raise ValueError("encoded_features cannot be less than n_features")
        for key,choices in {
            "relationship":("unknown","linear","smooth","nonlinear"),
            "cluster_geometry":("unknown","compact","elliptical","nonconvex"),
            "anomaly_pattern":("unknown","global","local","boundary","elliptical"),
            "runtime_budget":("normal","tight")
        }.items():
            if getattr(self,key) not in choices:
                raise ValueError(f"{key} must be one of {choices}")
        for name in ("prefer_interpretable","allow_preprocessing"):
            if type(getattr(self,name)) is not bool: raise ValueError(f"{name} must be boolean")

    def context(self):
        d=asdict(self)
        d["features_per_sample"]=self.n_features/self.n_samples
        d["samples_per_feature"]=self.n_samples/self.n_features
        d["encoded_ratio"]=(self.encoded_features/self.n_samples if self.encoded_features is not None else None)
        return d

def from_manual(task,values):
    values=dict(values)
    if "task" in values and task_name(values.pop("task"))!=task_name(task):
        raise ValueError("Profile task differs from requested task")
    allowed={f.name for f in fields(Facts)}-{"task"}
    unknown=set(values)-allowed
    if unknown: raise ValueError(f"Unknown profile facts: {sorted(unknown)}")
    return Facts(task=task,**values)

def split_input(data,task,target=None,label=None):
    """Use explicit target/label names; never guess the last column."""
    task=task_name(task)
    if not isinstance(data,pd.DataFrame) or data.empty or not data.columns.is_unique:
        raise ValueError("Provide a nonempty DataFrame with unique columns")
    if task in ("classification","regression"):
        if label is not None: raise ValueError("Use target for supervised tasks")
        if target is None or target not in data: raise ValueError("Specify an existing target column")
        X,y=data.drop(columns=target),data[target]
        if y.isna().any(): raise ValueError("The target contains missing values; clean it first")
        if task=="regression":
            if not pd.api.types.is_numeric_dtype(y) or not np.isfinite(y.to_numpy(dtype=float)).all():
                raise ValueError("Regression requires a finite numeric target")
            if y.nunique()<2: raise ValueError("Regression target is constant")
        elif y.nunique()<2:
            raise ValueError("Classification requires at least two classes")
    else:
        if target is not None: raise ValueError("Use label to explicitly exclude any reference labels from unsupervised input")
        if label is not None and label not in data: raise ValueError("The reference-label column was not found")
        X,y=data.drop(columns=label) if label is not None else data,None
    if X.shape[1]<1 or len(X)<2: raise ValueError("At least two rows and one predictor are required")
    return X,y

def from_dataframe(data,task,target=None,label=None,n_clusters=None,**preferences):
    task=task_name(task)
    X,y=split_input(data,task,target,label)
    n,p=X.shape
    numeric=X.select_dtypes(include="number")
    nnum=numeric.shape[1]
    missing=int(X.isna().sum().sum())
    numeric_finite=numeric.replace([np.inf,-np.inf],np.nan)
    inf=int(numeric_finite.isna().sum().sum()-numeric.isna().sum().sum())
    # Structural facts use all rows; sample for bounded statistical profiling.
    sample=numeric_finite.sample(min(n,3000),random_state=42).iloc[:,:64]
    constants=sum((X[c].nunique(dropna=True)<=1) for c in X.columns)
    categories=[c for c in X.columns if c not in numeric.columns]
    encoded=nnum+sum(max(1,int(X[c].nunique(dropna=True))) for c in categories)
    mean_corr=None;skew=None;target_corr=None
    if sample.shape[1]:
        sk=sample.skew().abs().dropna()
        skew=float(sk.median()) if len(sk) else None
        if sample.shape[1]>1:
            corr=sample.corr().to_numpy()
            vals=np.abs(corr[np.triu_indices_from(corr,k=1)])
            vals=vals[np.isfinite(vals)]
            mean_corr=float(np.clip(vals.mean(),0,1)) if len(vals) else None
        if task=="regression":
            aligned=y.loc[sample.index] if y.index.is_unique else None
            if aligned is not None:
                c=sample.corrwith(aligned).abs().dropna()
                target_corr=float(np.clip(c.max(),0,1)) if len(c) else None
    counts=y.value_counts() if task=="classification" else None
    return Facts(task,n,p,numeric_fraction=nnum/p,missing_fraction=missing/(n*p),
                 nonfinite_fraction=inf/(n*p),constant_fraction=constants/p,
                 encoded_features=encoded,mean_abs_corr=mean_corr,
                 median_abs_skew=skew,max_target_corr=target_corr,
                 class_count=len(counts) if counts is not None else None,
                 minority_fraction=float(counts.min()/n) if counts is not None else None,
                 n_clusters=n_clusters,**preferences)

def preparation(facts):
    """Advisory conditions; never silently impute/encode the actual input."""
    notes=[]
    if facts.missing_fraction is not None and facts.missing_fraction>0:
        notes.append("Handle missing predictors with a documented imputation or algorithm-specific policy.")
    if facts.nonfinite_fraction is not None and facts.nonfinite_fraction>0:
        notes.append("Replace or remove infinite values before fitting an estimator.")
    if facts.numeric_fraction is not None and facts.numeric_fraction<1:
        notes.append("Use appropriate categorical encoding/likelihoods; do not treat arbitrary category codes as Euclidean distances.")
    if facts.constant_fraction is not None and facts.constant_fraction>0:
        notes.append("Check constant predictors; they carry no variation.")
    if facts.task in ("clustering","anomaly"):
        notes.append("For distance/covariance methods, scale compatible numeric features; exclude reference labels from input.")
    if facts.task=="classification" and facts.minority_fraction is not None and facts.minority_fraction<.1:
        notes.append("Use stratified evaluation and metrics suitable for imbalance; accuracy alone may favor the majority class.")
    if facts.task=="regression":
        notes.append("Split before preprocessing and use fold-wise transformations; compare RMSE on identical held-out data.")
    if facts.task=="clustering":
        notes.append("ARI requires reference labels for evaluation; choose k using domain knowledge or validation, not the target column.")
    if facts.task=="anomaly":
        notes.append("Average precision requires known anomaly labels; without labels, the ranking is a recommendation, not measured AP.")
    return notes
