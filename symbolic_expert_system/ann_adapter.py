"""Prediction-only adapter for the original root models, without TensorFlow.

Only the supplied trusted project artifacts are loaded. Keras archives are
parsed as Dense weight matrices, with the saved architecture checked.
"""
import io,json,zipfile
from pathlib import Path
from functools import lru_cache
import hashlib
import numpy as np
import joblib
from .catalog import task_name,algorithm_names,ANN_IDS

ROOT=Path(__file__).resolve().parent.parent

def softmax(x):
    x=x-np.max(x,axis=-1,keepdims=True); v=np.exp(x)
    return v/v.sum(axis=-1,keepdims=True)

def activate(x,name):
    if name=="relu": return np.maximum(x,0)
    if name=="sigmoid": return 1/(1+np.exp(-np.clip(x,-70,70)))
    if name=="softmax": return softmax(x)
    if name=="linear": return x
    raise ValueError(f"Unsupported activation {name}")

def forward(x,layers):
    x=np.asarray(x,dtype=np.float32)
    for kernel,bias,act in layers:
        kernel,bias=np.asarray(kernel,dtype=np.float32),np.asarray(bias,dtype=np.float32)
        if kernel.ndim!=2 or kernel.shape[0]!=x.shape[-1] or bias.shape!=(kernel.shape[1],):
            raise ValueError("Model weight shape mismatch")
        if not np.isfinite(kernel).all() or not np.isfinite(bias).all(): raise ValueError("Non-finite model weights")
        x=activate(x@kernel+bias,act)
    if not np.isfinite(x).all(): raise ValueError("ANN returned non-finite scores")
    return x

def layers_from_arrays(weights,hidden_sizes,input_dim,output_dim,last):
    sizes=[input_dim,*hidden_sizes,output_dim]
    exp=[s for ni,no in zip(sizes[:-1],sizes[1:]) for s in ((ni,no),(no,))]
    if [np.shape(w) for w in weights]!=exp: raise ValueError("Unexpected original ANN weight shapes")
    return [(weights[i],weights[i+1],"relu" if i<len(weights)-2 else last) for i in range(0,len(weights),2)]

def read_keras(path,expected_units,final_activation):
    import h5py
    with zipfile.ZipFile(path) as f:
        config=json.loads(f.read("config.json"))
        if config["class_name"]!="Sequential": raise ValueError("Only the original Sequential models are supported")
        dense=[]
        for layer in config["config"]["layers"]:
            kind=layer["class_name"]
            if kind=="Dense":dense.append(layer["config"])
            elif kind not in ("InputLayer","Dropout"): raise ValueError(f"Unsupported model layer {kind}")
        if [d["units"] for d in dense]!=expected_units or [d["activation"] for d in dense]!=["relu"]*(len(dense)-1)+[final_activation]:
            raise ValueError("Keras architecture differs from expected original model")
        with h5py.File(io.BytesIO(f.read("model.weights.h5")),"r") as h:
            groups={}
            for g in h["layers"].values():
                v=g.get("vars")
                if v is not None and "0" in v and "1" in v:
                    name=v.attrs.get("name")
                    if isinstance(name,bytes):name=name.decode()
                    if not name or name in groups: raise ValueError("Invalid Dense weight group")
                    groups[name]=(v["0"][:],v["1"][:])
            if set(groups)!={d["name"] for d in dense}:
                raise ValueError("Unable to map Dense weights to saved layers")
            return [(groups[d["name"]][0],groups[d["name"]][1],d["activation"]) for d in dense]

def _bundle(root,task):
    root=Path(root)/"models"
    if task=="regression":
        p=root/"ANN1/ANN1.joblib";b=joblib.load(p)
        features,algos=b["features"],b["algos"]
        ens=[(b["scaler"],layers_from_arrays(w,[64,32],len(features),len(algos),"sigmoid")) for w in b["weights"]]
        return features,algos,ens,[p],"regression_relative_score"
    if task=="clustering":
        p=root/"ANN2/preprocessing.joblib"; m=root/"ANN2/ann2_clustering.keras";b=joblib.load(p)
        if b["transformation"]!="log1p": raise ValueError("Unexpected ANN2 feature transform")
        return b["features"],b["algos"],[(b["scaler"],read_keras(m,[64,32,5],"sigmoid"))],[p,m],"clipped_ARI_estimate"
    if task=="classification":
        p=root/"ANN3/infos.joblib";b=joblib.load(p); n=len(b["scalers"])
        if n!=5: raise ValueError("ANN3 requires five saved members")
        ps=[root/f"ANN3/ann3_{i}.keras" for i in range(n)]
        ens=[(sc,read_keras(m,[64,64,32,16,6],"linear")) for sc,m in zip(b["scalers"],ps)]
        return b["features"],b["algorithmes"],ens,[p,*ps],"classification_listwise_score"
    p=root/"ANN4/ann4_modele.joblib";b=joblib.load(p)
    scale=(b["moyenne"],b["ecart_type"])
    features,algos=b["features"],b["algos"]
    ens=[(scale,layers_from_arrays(w,[64,32],len(features),len(algos),"softmax")) for w in b["poids"]]
    return features,algos,ens,[p],"anomaly_listwise_score"

def _validate(bundle,task):
    features,algos,ens,_,_=bundle
    dims={"regression":12,"clustering":3,"classification":7,"anomaly":37}
    if len(features)!=dims[task] or len(set(features))!=len(features):
        raise ValueError("Unexpected meta-feature contract in saved model")
    if tuple(algos)!=algorithm_names(task): raise ValueError("Original ANN algorithm order does not match catalog")
    if not ens: raise ValueError("No model members present")

@lru_cache(maxsize=8)
def _load(root,task):
    b=_bundle(root,task);_validate(b,task);return b

def feature_contract(task,root=ROOT):
    task=task_name(task);b=_load(str(Path(root).resolve()),task)
    return {"task":task,"model_id":ANN_IDS[task],"features":list(b[0]),"algorithms":list(b[1])}

def predict_meta(task,meta,root=ROOT):
    task=task_name(task)
    features,algos,ensemble,paths,kind=_load(str(Path(root).resolve()),task)
    missing=[f for f in features if f not in meta]
    if missing: raise ValueError(f"Missing ANN meta-features: {missing}")
    x=np.array([[float(meta[f]) for f in features]],dtype=np.float64)
    if not np.isfinite(x).all(): raise ValueError("ANN meta-features must be finite")
    if task in ("clustering","classification"):
        if (x<0).any(): raise ValueError("ANN2/ANN3 count meta-features cannot be negative")
        x=np.log1p(x.astype(np.float32) if task=="classification" else x)
    preds=[]
    for scale,layers in ensemble:
        mean,std=(scale if task=="anomaly" else (scale.mean_,scale.scale_))
        mean,std=np.asarray(mean),np.asarray(std)
        if mean.shape!=(len(features),) or std.shape!=mean.shape or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
            raise ValueError("Invalid ANN scaler")
        if task=="classification":
            # Original sklearn transform preserves float32, including each intermediate step.
            z=x.copy();z-=mean;z/=std
        else:
            z=(x-mean)/std
        if task=="anomaly": z=np.clip(z,-4,4)
        y=forward(z,layers)
        if task=="classification": y=softmax(y)
        preds.append(y[0])
    p=np.mean(preds,axis=0)
    if p.shape!=(len(algos),): raise ValueError("Model output dimension mismatch")
    return {"model_id":ANN_IDS[task],"scores":{a:float(v) for a,v in zip(algos,p)},
            "ranking":sorted(algos,key=lambda a:(-p[algos.index(a)],algos.index(a))),
            "meta_features":{f:float(meta[f]) for f in features},"score_type":kind,
            "model_files":[str(p.relative_to(Path(root).resolve())) for p in paths],
            "model_hashes":{str(p.relative_to(Path(root).resolve())):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "members":len(ensemble)}
