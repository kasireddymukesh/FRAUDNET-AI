import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import networkx as nx
from src.core import make_demo_data, load_transactions, cap_transactions, train_models, find_rings, save_alert, read_alerts, update_alert

st.set_page_config(page_title="FRAUDNET AI",page_icon="🕸️",layout="wide")
st.markdown("""<style>
.main {background:#0b1020;color:#e8edf7}
[data-testid="stMetric"] {background:#141d32;padding:14px;border:1px solid #293653;border-radius:12px}
.stTabs [data-baseweb="tab"]{font-weight:650}
</style>""",unsafe_allow_html=True)
st.title("🕸️ FRAUDNET AI")
st.caption("Graph Neural Network-based financial fraud ring detection and investigation")
st.info("Research / hackathon prototype. Synthetic device and beneficiary links are generated proxies, not real banking observations. Do not use for production decisions.")

with st.sidebar:
    st.header("Data & controls")
    source=st.radio("Dataset",["Built-in synthetic demo","Upload transaction CSV"])
    uploaded=st.file_uploader("Upload CSV",type=["csv"]) if source=="Upload transaction CSV" else None
    threshold=st.slider("Fraud risk threshold",0.05,0.95,0.50,0.05)
    run=st.button("⚡ Run graph detection",type="primary",use_container_width=True)
    st.markdown("---")
    st.caption("Expected columns: nameOrig, nameDest, amount. Optional: step, type, isFraud.")
    max_accounts=st.slider("Maximum accounts in graph",200,1500,1000,100)

if "result" not in st.session_state: st.session_state.result=None
if run or st.session_state.result is None:
    try:
        if source=="Upload transaction CSV":
            if uploaded is None: st.warning("Upload a CSV first."); st.stop()
            tx=load_transactions(pd.read_csv(uploaded))
            tx=cap_transactions(tx,max_accounts=max_accounts)
        else:
            tx,_=make_demo_data()
            tx=load_transactions(tx)
        with st.spinner("Building graph and training GraphSAGE + baseline..."):
            st.session_state.tx=tx
            st.session_state.result=train_models(tx,threshold)
            st.session_state.threshold=threshold
    except Exception as e:
        st.error(f"Detection could not run: {e}")
        st.stop()
r=st.session_state.result
if st.session_state.get("threshold")!=threshold:
    st.session_state.result=train_models(st.session_state.tx,threshold)
    st.session_state.threshold=threshold
    r=st.session_state.result

tabs=st.tabs(["Overview","Fraud rings","Graph explorer","Model evaluation","Audit log","Data dictionary"])
with tabs[0]:
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Transactions",f"{len(st.session_state.tx):,}")
    c2.metric("Account nodes",f"{len(r['ids']):,}")
    c3.metric("Flagged accounts",sum(r["gnn"]>=threshold))
    c4.metric("Detected rings",len(find_rings(r,threshold)))
    st.subheader("Detection pipeline")
    st.markdown("**Transactions → heterogeneous relationship graph → GraphSAGE node scoring → suspicious connected groups → investigator review**")
    st.caption("Account-level labels are projected from transaction labels: an account is positive when it appears as either endpoint of a labeled fraud transaction.")
    st.subheader("Highest-risk accounts")
    top=pd.DataFrame({"Account":r["ids"],"GNN risk":r["gnn"],"Baseline risk":r["rf"],"Ground truth":r["labels"]})
    st.dataframe(top.sort_values("GNN risk",ascending=False).head(15),use_container_width=True,hide_index=True)
with tabs[1]:
    st.subheader("Detected suspicious groups")
    rings=find_rings(r,threshold)
    if not rings: st.warning("No connected flagged group found at this threshold. Lower the threshold to inspect more candidates.")
    for ring in rings[:30]:
        with st.expander(f"{ring['ring_id']} · risk {ring['risk']:.1%} · {len(ring['members'])} accounts · {ring['edges']} links"):
            st.write("Members:",", ".join(ring["members"]))
            evidence=[]
            for u,v,d in r["G"].subgraph(ring["members"]).edges(data=True):
                evidence.append({"From":u,"To":v,"Amount":d.get("amount",0),"Fraud label":d.get("fraud",0)})
            st.dataframe(pd.DataFrame(evidence),use_container_width=True,hide_index=True)
            if st.button("Save alert to audit log",key=f"save{ring['ring_id']}"):
                save_alert("Pending",ring["ring_id"],ring["risk"],evidence)
                st.success("Alert recorded.")
with tabs[2]:
    st.subheader("Relationship graph explorer")
    accounts=r["ids"]
    selected=st.selectbox("Select account",accounts,index=0)
    hops=st.slider("Neighbourhood depth",1,2,1)
    nodes={selected}
    frontier={selected}
    for _ in range(hops):
        nxt=set()
        for n in frontier: nxt.update(r["G"].neighbors(n))
        nodes|=nxt; frontier=nxt
    sub=r["G"].subgraph(nodes).copy()
    # Keep the chart readable
    if len(sub)>100:
        nodes={selected}|set(list(r["G"].neighbors(selected))[:99]); sub=r["G"].subgraph(nodes).copy()
    pos=nx.spring_layout(sub,seed=11,k=0.8)
    edge_x=[];edge_y=[]
    for u,v in sub.edges():
        edge_x += [pos[u][0],pos[v][0],None]; edge_y += [pos[u][1],pos[v][1],None]
    node_x=[];node_y=[];colors=[];texts=[];sizes=[]
    for n,d in sub.nodes(data=True):
        node_x.append(pos[n][0]);node_y.append(pos[n][1])
        kind=d.get("kind","account")
        if kind=="account":
            p=r["gnn"][accounts.index(n)]
            colors.append(p);sizes.append(18 if n==selected else 12);texts.append(f"{n}<br>GNN risk: {p:.1%}")
        else:
            colors.append(0.15);sizes.append(9);texts.append(f"{n}<br>{kind} (synthetic proxy)")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=edge_x,y=edge_y,mode="lines",line=dict(width=1,color="#53627e"),hoverinfo="none"))
    fig.add_trace(go.Scatter(x=node_x,y=node_y,mode="markers+text",text=[n for n in sub.nodes()],textposition="top center",
        hovertext=texts,hoverinfo="text",marker=dict(size=sizes,color=colors,colorscale="Turbo",cmin=0,cmax=1,
        colorbar=dict(title="Account risk"),line=dict(width=1,color="#d8e1f0"))))
    fig.update_layout(height=620,showlegend=False,margin=dict(l=5,r=5,t=10,b=5),paper_bgcolor="#0b1020",
                      plot_bgcolor="#0b1020",font_color="#e8edf7",xaxis=dict(visible=False),yaxis=dict(visible=False))
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Account-to-account edges come from uploaded transactions. Device and beneficiary links are synthetic, deterministic proxies because PaySim does not provide real device/beneficiary IDs.")
    st.subheader("Suspicious path evidence")
    targets=[a for a in accounts if a!=selected]
    target=st.selectbox("Trace to account",targets,index=0)
    try:
        p=nx.shortest_path(r["G"],selected,target)
        st.code("  →  ".join(p))
        st.write(f"Path length: {len(p)-1} edges. A path is structural evidence, not proof of fraud.")
    except nx.NetworkXNoPath: st.write("No path found.")
with tabs[3]:
    st.subheader("Graph model vs non-graph baseline")
    m=pd.DataFrame([
        {"Model":"GraphSAGE GNN",**{k:r["gnn_metrics"][k] for k in ["precision","recall","f1","average_precision"]}},
        {"Model":"Random Forest (account features only)",**{k:r["rf_metrics"][k] for k in ["precision","recall","f1","average_precision"]}}
    ])
    st.dataframe(m,use_container_width=True,hide_index=True)
    st.caption("Metrics are measured on a held-out account-node split. Results depend on dataset and label construction; synthetic demo metrics are not real-world banking accuracy.")
    st.subheader("Threshold trade-off")
    from sklearn.metrics import precision_score,recall_score
    y=r["labels"][r["test_idx"]]; probs=r["gnn"][r["test_idx"]]
    rows=[]
    for t in np.arange(.05,.96,.05):
        pred=(probs>=t).astype(int)
        rows.append({"Threshold":round(float(t),2),"Precision":precision_score(y,pred,zero_division=0),
                     "Recall":recall_score(y,pred,zero_division=0)})
    st.line_chart(pd.DataFrame(rows).set_index("Threshold"))
    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
    st.subheader("Hard-negative review")
    hard=[]
    for a,p,label in zip(r["ids"],r["gnn"],r["labels"]):
        f=r["features"].loc[a]
        if label==0 and f.sent_count>=30:
            hard.append({"Account":a,"Sent transactions":int(f.sent_count),"GNN risk":float(p),"False positive":bool(p>=threshold)})
    st.dataframe(pd.DataFrame(hard).sort_values("GNN risk",ascending=False).head(20) if hard else pd.DataFrame(),
                 use_container_width=True,hide_index=True)
    st.caption("High-activity legitimate accounts are intentionally included in the synthetic demo as hard negatives. False positives are shown rather than hidden.")
with tabs[4]:
    st.subheader("Auditable investigator decisions")
    alerts=read_alerts()
    if alerts.empty: st.info("No saved alerts yet. Save a detected ring from the Fraud rings tab.")
    else:
        st.dataframe(alerts,use_container_width=True,hide_index=True)
        aid=st.selectbox("Alert ID",alerts.id.tolist())
        decision=st.selectbox("Investigator decision",["Confirmed","Dismissed","Pending"])
        if st.button("Update decision"):
            update_alert(aid,decision); st.success("Decision updated."); st.rerun()
with tabs[5]:
    st.subheader("Data assumptions and ground truth")
    st.markdown("""
- **Account nodes:** unique `nameOrig` and `nameDest` values.
- **Transfer edges:** each transaction creates an account-to-account relationship; amount, step and transaction type are retained as edge evidence.
- **Device / beneficiary nodes:** deterministic synthetic proxies are generated because PaySim does not contain real device IDs or beneficiary identity fields. They must never be described as observed real-world facts.
- **Labels:** `isFraud=1` transaction labels are projected to both endpoint accounts. An account is positive if it participates in at least one labeled fraud transaction. This is weak account-level supervision, not independently verified ring ground truth.
- **GraphSAGE:** combines each account's own feature vector with mean neighbour features across two message-passing layers.
- **Baseline:** Random Forest trained on the same account feature table without graph message passing.
- **Hard negatives:** legitimate high-activity accounts are injected in the synthetic demo and surfaced when flagged.
- **Audit:** SQLite stores ring ID, risk, evidence, timestamp and investigator status.
""")
    st.code("CSV required: nameOrig,nameDest,amount\nOptional: step,type,isFraud",language="text")
