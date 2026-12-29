"""Extract the exact meta-feature contracts from the original ANN notebooks.

This module does not retrain an ANN; regression and anomaly landmark fits are
the small input probes required by the original models.
"""
import numpy as np
import pandas as pd
from scipy.stats import skew,kurtosis,rankdata
from sklearn.model_selection import KFold,cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor,LocalOutlierFactor,NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from .catalog import algorithm_names

def numeric_matrix(X):
    if not all(pd.api.types.is_numeric_dtype(c) for _,c in X.items()):
        raise ValueError("ANN landmark extraction requires all numeric predictors; prepare a separately encoded dataset.")
    a=X.to_numpy(dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("ANN landmark extraction requires finite values; impute/clean predictors before requesting ANN scores.")
    return a

def regression(X,y):
    n,p=X.shape
    numeric_matrix(X)
    y=np.asarray(y,dtype=float)
    if n<9: raise ValueError("ANN1 regression landmarks require at least 9 observations")
    corr=X.corrwith(pd.Series(y,index=X.index)).abs().fillna(0)
    ys=pd.Series(y)
    f={"log_n":np.log(n),"log_p":np.log(p),"ratio":p/n,
       "corr_max":corr.max(),"corr_moy":corr.mean(),"skew_y":ys.skew(),"kurt_y":ys.kurt()}
    # pandas sample contract from ANN1 notebook; use positions to avoid duplicate indexes.
    positions=pd.Series(np.arange(n)).sample(min(n,2000),random_state=42).to_numpy()
    cv=KFold(3,shuffle=True,random_state=42)
    probes={"r2_lin":LinearRegression(),"r2_arbre":DecisionTreeRegressor(max_depth=3,random_state=42),
            "r2_knn":make_pipeline(StandardScaler(),KNeighborsRegressor(5))}
    for k,m in probes.items():
        v=float(cross_val_score(m,X.iloc[positions],y[positions],cv=cv,scoring="r2",error_score="raise").mean())
        f[k]=max(v,-1) if np.isfinite(v) else 0.0
    f["arbre_moins_lin"]=f["r2_arbre"]-f["r2_lin"]
    f["knn_moins_lin"]=f["r2_knn"]-f["r2_lin"]
    return {k:float(v) if np.isfinite(v) else 0.0 for k,v in f.items()}

def classification(X,y):
    n,p=X.shape
    num=X.select_dtypes("number").shape[1]
    missing=int(X.isna().sum().sum())
    return {"n_samples":n,"n_features_reported":p+1,"n_numeric_features_reported":num,
            "n_categorical_features_reported":p-num+1,"n_missing_values_reported":missing,
            "n_classes":int(pd.Series(y).nunique()),"missing_ratio":missing/(n*p)}

def clustering(X,k):
    if k is None or not 2<=k<=len(X): raise ValueError("ANN2 requires a valid cluster count k")
    return {"n_samples":len(X),"n_input_features":X.shape[1],"reference_k":k}

def anomaly(X,seed=0):
    raw=numeric_matrix(X)
    if len(raw)<30: raise ValueError("ANN4 requires at least 30 observations")
    # Same random, label-free inference sampling as ANN4 notebook.
    rng=np.random.default_rng(seed)
    X=raw[rng.choice(len(raw),min(2000,len(raw)),replace=False)]
    Z=np.clip(StandardScaler().fit_transform(X),-10,10)
    if Z.shape[1]>50:
        Z=PCA(min(50,Z.shape[0],Z.shape[1]),random_state=seed).fit_transform(Z)
    algos=algorithm_names("anomaly")
    funcs=[
        lambda:-IsolationForest(random_state=seed).fit(Z).score_samples(Z),
        lambda:-LocalOutlierFactor(n_neighbors=20).fit(Z).negative_outlier_factor_,
        lambda:-OneClassSVM(nu=.1,gamma="scale").fit(Z).decision_function(Z),
        lambda:-EllipticEnvelope(random_state=seed).fit(Z).score_samples(Z),
    ]
    scores=[]
    for a,fn in zip(algos,funcs):
        try:
            s=np.asarray(fn(),dtype=float).ravel()
            if len(s)!=len(Z) or not np.isfinite(s).all(): raise ValueError("non-finite or invalid detector scores")
            scores.append(s)
        except Exception as exc:
            # Original code substituted zero scores. Abstain instead of hiding a failure.
            raise ValueError(f"ANN4 landmark {a} failed; use symbolic mode or clean/prepare data: {exc}") from exc
    S=np.array(scores)
    n,d=X.shape
    corr=np.nan_to_num(np.corrcoef(Z,rowvar=False)) if Z.shape[1]>1 else np.ones((1,1))
    hors=np.abs(corr[np.triu_indices_from(corr,1)]) if len(corr)>1 else np.zeros(1)
    var=PCA().fit(Z).explained_variance_ratio_
    if not np.isfinite(var).all(): raise ValueError("ANN4 needs non-constant numeric data")
    dist=NearestNeighbors(n_neighbors=11).fit(Z).kneighbors(Z)[0][:,1:].mean(1)
    sk,ku=np.abs(np.nan_to_num(skew(Z))),np.nan_to_num(kurtosis(Z))
    f={"log_n":np.log(n),"log_d":np.log(d),"d_sur_n":d/n,
       "binaires":np.mean([len(np.unique(c))<=2 for c in X.T]),
       "uniques":np.median([len(np.unique(c))/n for c in X.T]),
       "asym":np.log1p(np.median(sk)),"asym_max":np.log1p(sk.max()),
       "kurt":np.sign(np.median(ku))*np.log1p(abs(np.median(ku))),
       "corr_moy":hors.mean(),"pca1":var[0],"dim_eff":np.searchsorted(np.cumsum(var),.9)/len(var),
       "knn_cv":dist.std()/(dist.mean()+1e-9),"knn_queue":np.quantile(dist,.99)/(np.median(dist)+1e-9)}
    feats={f"f_{k}":v for k,v in f.items()}
    R=np.array([rankdata(s) for s in S]); C=np.nan_to_num(np.corrcoef(R)); consensus=R.mean(0)
    k=max(10,n//20);tops=[set(np.argsort(-s)[:k]) for s in S]
    for i,a in enumerate(algos):
        s=(S[i]-np.median(S[i]))/(np.subtract(*np.percentile(S[i],[75,25]))+1e-9)
        s=np.clip(s,-50,50)
        feats[f"l_skew_{a}"]=np.nan_to_num(skew(s))
        feats[f"l_queue_{a}"]=np.log1p(max(0,np.quantile(s,.95)))
        feats[f"l_consensus_{a}"]=np.nan_to_num(np.corrcoef(R[i],consensus)[0,1])
        for j in range(i+1,4):
            feats[f"l_corr_{i}{j}"]=C[i,j]
            feats[f"l_top_{i}{j}"]=len(tops[i]&tops[j])/k
    return {k:float(v) for k,v in feats.items()}

def extract(task,X,y=None,k=None):
    if task=="regression": return regression(X,y)
    if task=="classification": return classification(X,y)
    if task=="clustering": return clustering(X,k)
    return anomaly(X)
