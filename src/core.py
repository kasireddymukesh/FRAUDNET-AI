from __future__ import annotations
import hashlib, sqlite3, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import networkx as nx
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["sent_count","recv_count","sent_total","recv_total","mean_amount","max_amount",
            "fraud_tx_count","unique_counterparties","activity_ratio","device_degree","beneficiary_degree"]

def _stable_int(value, mod):
    return int(hashlib.sha256(str(value).encode()).hexdigest()[:12], 16) % mod

def make_demo_data(n_accounts=180, seed=17):
    """Create transparent synthetic transactions with rings, legitimate high-activity hard negatives."""
    rng = np.random.default_rng(seed)
    accounts = [f"A{i:04d}" for i in range(n_accounts)]
    rows=[]
    # normal background transfers
    for _ in range(n_accounts*8):
        a,b = rng.choice(accounts,2,replace=False)
        rows.append((a,b,float(rng.lognormal(4.0,0.8)),int(rng.integers(1,500)),0,"TRANSFER"))
    # legitimate high-activity accounts: many ordinary transfers, explicitly negative
    for hub in accounts[:5]:
        for _ in range(75):
            other = rng.choice(accounts[20:])
            if other == hub: continue
            rows.append((hub,other,float(rng.uniform(20,600)),int(rng.integers(1,500)),0,"TRANSFER"))
    # coordinated rings: small pass-through transfers and shared device/beneficiary patterns
    ring_ids=[]
    for r in range(max(3,n_accounts//60)):
        ring = accounts[10+r*5:15+r*5]
        if len(ring)<4: break
        ring_ids.extend(ring)
        for i in range(len(ring)):
            for j in range(1,3):
                rows.append((ring[i],ring[(i+j)%len(ring)],float(rng.uniform(5,90)),int(rng.integers(1,500)),1,"TRANSFER"))
        for _ in range(10):
            rows.append((rng.choice(ring),f"EXT_BEN_{r}",float(rng.uniform(100,900)),int(rng.integers(1,500)),1,"CASH_OUT"))
    tx=pd.DataFrame(rows,columns=["nameOrig","nameDest","amount","step","isFraud","type"])
    # account ground truth: account involved as origin/destination in a labeled fraud transaction
    fraud=set(tx.loc[tx.isFraud==1,"nameOrig"]) | set(tx.loc[tx.isFraud==1,"nameDest"])
    labels=pd.DataFrame({"account_id":accounts,"label":[int(a in fraud) for a in accounts]})
    return tx, labels

def load_transactions(df):
    d=df.copy()
    aliases={"origin":"nameOrig","source":"nameOrig","from":"nameOrig","account_from":"nameOrig",
             "destination":"nameDest","target":"nameDest","to":"nameDest","account_to":"nameDest",
             "transaction_amount":"amount","fraud":"isFraud","label":"isFraud"}
    d=d.rename(columns={c:aliases.get(c.lower(),c) for c in d.columns})
    required=["nameOrig","nameDest","amount"]
    missing=[c for c in required if c not in d.columns]
    if missing: raise ValueError(f"Missing required columns: {missing}. Expected nameOrig, nameDest, amount.")
    if "step" not in d: d["step"]=np.arange(len(d))+1
    if "type" not in d: d["type"]="TRANSFER"
    if "isFraud" not in d: d["isFraud"]=0
    d=d[["nameOrig","nameDest","amount","step","type","isFraud"]].dropna(subset=["nameOrig","nameDest","amount"])
    d["nameOrig"]=d.nameOrig.astype(str); d["nameDest"]=d.nameDest.astype(str)
    d["amount"]=pd.to_numeric(d.amount,errors="coerce").fillna(0).clip(lower=0)
    d["step"]=pd.to_numeric(d.step,errors="coerce").fillna(0)
    d["isFraud"]=pd.to_numeric(d.isFraud,errors="coerce").fillna(0).astype(int).clip(0,1)
    return d


def cap_transactions(tx, max_accounts=1200, max_rows=30000, seed=42):
    """Bound graph size for dense GraphSAGE adjacency; retain labeled-fraud endpoints first."""
    d=tx.copy()
    if len(d)>max_rows:
        fraud=d[d.isFraud==1]
        normal=d[d.isFraud==0]
        keep_n=max(0,max_rows-len(fraud))
        d=pd.concat([fraud,normal.sample(n=min(keep_n,len(normal)),random_state=seed)])
    degree=pd.concat([d.nameOrig,d.nameDest]).value_counts()
    fraud=d[d.isFraud==1]
    priority=list(dict.fromkeys(list(fraud.nameOrig)+list(fraud.nameDest)))
    chosen=priority[:max_accounts]
    if len(chosen)<max_accounts:
        chosen += [a for a in degree.index if a not in set(chosen)][:max_accounts-len(chosen)]
    chosen=set(chosen)
    d=d[d.nameOrig.isin(chosen)&d.nameDest.isin(chosen)].copy()
    if d.empty:
        raise ValueError("No transactions remain after graph-size sampling. Try a different dataset or raise the account limit.")
    return d

def build_account_table(tx):
    ids=sorted(set(tx.nameOrig)|set(tx.nameDest))
    out=pd.DataFrame(index=ids)
    sent=tx.groupby("nameOrig")
    recv=tx.groupby("nameDest")
    out["sent_count"]=sent.size(); out["recv_count"]=recv.size()
    out["sent_total"]=sent.amount.sum(); out["recv_total"]=recv.amount.sum()
    out["mean_amount"]=pd.concat([sent.amount.mean(),recv.amount.mean()]).groupby(level=0).mean()
    out["max_amount"]=pd.concat([sent.amount.max(),recv.amount.max()]).groupby(level=0).max()
    out["fraud_tx_count"]=pd.concat([tx[tx.isFraud==1].groupby("nameOrig").size(),
                                      tx[tx.isFraud==1].groupby("nameDest").size()]).groupby(level=0).sum()
    cp=pd.concat([tx[["nameOrig","nameDest"]].rename(columns={"nameOrig":"account","nameDest":"other"}),
                  tx[["nameDest","nameOrig"]].rename(columns={"nameDest":"account","nameOrig":"other"})])
    out["unique_counterparties"]=cp.groupby("account").other.nunique()
    out=out.fillna(0)
    out["activity_ratio"]=(out.sent_count+1)/(out.recv_count+1)
    # Transparent synthetic metadata: PaySim has no device IDs. These are generated proxies, not observed facts.
    out["device_degree"]=[1+_stable_int(a,4) for a in out.index]
    out["beneficiary_degree"]=[1+_stable_int("b"+a,6) for a in out.index]
    return out[FEATURES].astype(float)

def account_labels(tx, ids):
    # Transaction-level PaySim labels are projected to accounts: either endpoint of a labeled fraud transaction.
    fraud=tx[tx.isFraud==1]
    positive=set(fraud.nameOrig)|set(fraud.nameDest)
    return np.array([int(a in positive) for a in ids],dtype=np.int64)

class SAGE(nn.Module):
    def __init__(self, nfeat, hidden=32):
        super().__init__()
        self.lin1=nn.Linear(nfeat*2,hidden)
        self.lin2=nn.Linear(hidden*2,1)
    def forward(self,x,adj):
        deg=adj.sum(1,keepdim=True).clamp(min=1)
        neigh=(adj@x)/deg
        h=torch.relu(self.lin1(torch.cat([x,neigh],1)))
        deg2=adj.sum(1,keepdim=True).clamp(min=1)
        neigh2=(adj@h)/deg2
        return self.lin2(torch.cat([h,neigh2],1)).squeeze(1)

def make_graph(tx, ids):
    idx={a:i for i,a in enumerate(ids)}
    A=np.zeros((len(ids),len(ids)),dtype=np.float32)
    G=nx.Graph()
    for a in ids: G.add_node(a,kind="account")
    for r in tx.itertuples():
        a,b=r.nameOrig,r.nameDest
        if a in idx and b in idx and a!=b:
            A[idx[a],idx[b]]=1; A[idx[b],idx[a]]=1
            G.add_edge(a,b,amount=float(r.amount),step=float(r.step),fraud=int(r.isFraud))
    # Synthetic device and beneficiary links. Explicitly labelled as derived proxies.
    for a in ids:
        device=f"DEV_{_stable_int(a, max(8,len(ids)//12)):03d}"
        ben=f"BEN_{_stable_int('ben'+a, max(12,len(ids)//8)):03d}"
        G.add_node(device,kind="device",synthetic=True); G.add_edge(a,device,relation="synthetic_shared_device")
        G.add_node(ben,kind="beneficiary",synthetic=True); G.add_edge(a,ben,relation="synthetic_beneficiary")
    A += np.eye(len(ids),dtype=np.float32)
    return G,A

def train_models(tx, threshold=0.5, seed=42):
    feat=build_account_table(tx); ids=list(feat.index); y=account_labels(tx,ids)
    G,A=make_graph(tx,ids)
    scaler=StandardScaler(); X=scaler.fit_transform(feat.values).astype(np.float32)
    # Split only labeled account nodes. If only one class, fail clearly.
    if len(np.unique(y))<2: raise ValueError("Training requires both normal and fraud-labeled accounts.")
    all_idx=np.arange(len(y))
    strat=y if min(np.bincount(y))>=2 else None
    tr,te=train_test_split(all_idx,test_size=0.25,random_state=seed,stratify=strat)
    torch.manual_seed(seed)
    model=SAGE(X.shape[1])
    opt=torch.optim.Adam(model.parameters(),lr=0.01,weight_decay=1e-4)
    xt=torch.tensor(X); at=torch.tensor(A); yt=torch.tensor(y,dtype=torch.float32)
    pos=max(1,int(y[tr].sum())); neg=max(1,len(tr)-pos)
    lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/pos]))
    model.train()
    for _ in range(100):
        opt.zero_grad(); logits=model(xt,at); loss=lossfn(logits[tr],yt[tr]); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): gnn_prob=torch.sigmoid(model(xt,at)).numpy()
    rf=RandomForestClassifier(n_estimators=160,max_depth=8,class_weight="balanced",random_state=seed)
    rf.fit(X[tr],y[tr]); rf_prob=rf.predict_proba(X)[:,1]
    def metrics(prob):
        pred=(prob[te]>=threshold).astype(int)
        return {"precision":precision_score(y[te],pred,zero_division=0),
                "recall":recall_score(y[te],pred,zero_division=0),
                "f1":f1_score(y[te],pred,zero_division=0),
                "average_precision":average_precision_score(y[te],prob[te]) if len(np.unique(y[te]))>1 else 0.0,
                "confusion":confusion_matrix(y[te],pred,labels=[0,1]).tolist()}
    return {"ids":ids,"features":feat,"labels":y,"G":G,"A":A,"gnn":gnn_prob,"rf":rf_prob,
            "gnn_metrics":metrics(gnn_prob),"rf_metrics":metrics(rf_prob),"test_idx":te,
            "train_idx":tr,"threshold":threshold}

def find_rings(result, threshold):
    G=result["G"]; prob=result["gnn"]; ids=result["ids"]
    flagged={a for a,p in zip(ids,prob) if p>=threshold}
    sub=G.subgraph(flagged).copy()
    groups=[]
    for comp in nx.connected_components(sub):
        if len(comp)>=2:
            members=sorted(comp)
            groups.append({"ring_id":f"RING-{len(groups)+1:03d}","members":members,
                           "risk":float(np.mean([prob[ids.index(a)] for a in members])),
                           "edges":int(sub.subgraph(comp).number_of_edges())})
    return sorted(groups,key=lambda x:x["risk"],reverse=True)

def path_evidence(G, source, target):
    try:
        p=nx.shortest_path(G,source,target)
        return p
    except Exception: return []

def save_alert(status, ring_id, risk, evidence, db_path="data/fraudnet_audit.db"):
    Path(db_path).parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(db_path)
    con.execute("""CREATE TABLE IF NOT EXISTS alerts(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ring_id TEXT, risk REAL, evidence TEXT,
        timestamp TEXT DEFAULT CURRENT_TIMESTAMP, status TEXT DEFAULT 'Pending')""")
    con.execute("INSERT INTO alerts(ring_id,risk,evidence,status) VALUES(?,?,?,?)",
                (ring_id,float(risk),str(evidence),status))
    con.commit(); con.close()

def read_alerts(db_path="data/fraudnet_audit.db"):
    if not Path(db_path).exists(): return pd.DataFrame()
    con=sqlite3.connect(db_path)
    d=pd.read_sql_query("SELECT * FROM alerts ORDER BY id DESC",con); con.close()
    return d

def update_alert(alert_id,status,db_path="data/fraudnet_audit.db"):
    con=sqlite3.connect(db_path)
    con.execute("UPDATE alerts SET status=? WHERE id=?",(status,int(alert_id)))
    con.commit(); con.close()
