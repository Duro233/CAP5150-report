"""Recompute DREAD means, tiers, coverage, rank sensitivity, alternative schemes.
Usage: pip install numpy pandas scipy matplotlib && python analysis.py"""
import numpy as np, pandas as pd
from scipy.stats import kendalltau
df = pd.read_csv("scores.csv")
F = ["D","R","E","A","Di"]
X = df[F].to_numpy(float)
tier = lambda m: np.where(m>=7.0,"H",np.where(m>=5.0,"M","L"))
rank = lambda m: pd.Series(-np.asarray(m)).rank(method="min").astype(int).to_numpy()
df["mean"] = X.mean(1); df["tier"] = tier(df["mean"].to_numpy()); df["rank"] = rank(df["mean"])
print(df[["id","threat","stride","mean","tier","rank"]].to_string(index=False))

cats = set("".join(df.stride).replace("/",""))
elements = ["E1","E2","E3","P1","P2","D1","F1","F2","F3","F4","F5"]
hit = set(";".join(df.elements).split(";"))
print("\nSTRIDE categories covered:", len(cats), "/ 6")
print("DFD elements touched:", len(hit&set(elements)), "/ 11 | untouched:", [e for e in elements if e not in hit])

# Monte Carlo: every score perturbed by -1/0/+1, clipped to [1,10]
rng = np.random.default_rng(0); N = 10000
base_rank = df["rank"].to_numpy(); base_tier = df["tier"].to_numpy()
ranks = np.zeros((N,len(df)),int); tiers = np.empty((N,len(df)),object)
for i in range(N):
    Y = np.clip(X + rng.integers(-1,2,X.shape),1,10); m = Y.mean(1)
    ranks[i] = rank(m); tiers[i] = tier(m)
out = pd.DataFrame({"id":df.id,"base_rank":base_rank,
  "rank_5pct":np.percentile(ranks,5,axis=0).astype(int),
  "rank_95pct":np.percentile(ranks,95,axis=0).astype(int),
  "P_same_rank":(ranks==base_rank).mean(0).round(3),
  "P_same_tier":(tiers==base_tier).mean(0).round(3)})
print("\nMonte Carlo, N=%d"%N); print(out.to_string(index=False))
out.to_csv("sensitivity.csv",index=False); df.to_csv("results.csv",index=False)
dist = pd.DataFrame({f"rank{k}":(ranks==k).mean(0) for k in range(1,8)}, index=df.id)
dist.round(3).to_csv("rank_distribution.csv"); print("\nP(rank=k):"); print(dist.round(3).to_string())

# Pairwise ordering confidence: P(score_i > score_j) under the same noise model
rng2 = np.random.default_rng(1); M = np.zeros((N,len(df)))
for i in range(N):
    M[i] = np.clip(X + rng2.integers(-1,2,X.shape),1,10).mean(1)
pw = pd.DataFrame([[ (M[:,i]>M[:,j]).mean() if i!=j else np.nan for j in range(len(df))] for i in range(len(df))],index=df.id,columns=df.id)
pw.round(3).to_csv("pairwise.csv"); print("\nP(row threat scores above column threat):"); print(pw.round(2).to_string())

# Alternative scoring schemes
D,R,E,A,Di = X.T
schemes = {"S0 equal mean (baseline)": X.mean(1),
  "S1 impact-weighted (2D+R+E+2A+Di)/7": (2*D+R+E+2*A+Di)/7,
  "S2 likelihood-weighted (D+2R+2E+A+2Di)/8": (D+2*R+2*E+A+2*Di)/8,
  "S3 likelihood x impact": ((R+E+Di)/3)*((D+A)/2)}
print("\nAlternative schemes (rank order, Kendall tau vs baseline):")
rows=[]
for k,v in schemes.items():
    r = rank(v); tau = kendalltau(base_rank,r).statistic
    order = " > ".join(df.id.to_numpy()[np.argsort(-v,kind="stable")])
    print(f"  {k}: {order} | tau={tau:.2f}"); rows.append((k,order,round(tau,2)))
pd.DataFrame(rows,columns=["scheme","order","tau"]).to_csv("alt_schemes.csv",index=False)

# Drop-one-factor
print("\nDrop-one-factor:")
for j,f in enumerate(F):
    m = np.delete(X,j,axis=1).mean(1)
    print(f"  without {f:2s}:", " > ".join(df.id.to_numpy()[np.argsort(-m,kind='stable')]))

# Mean and max score by layer and by STRIDE category (layer assignment is the author's)
layer = {"T1":"Device","T3":"Device","T7":"Device","T2":"Communication","T5":"Communication","T4":"Application","T6":"Application"}
df["layer"] = df.id.map(layer)
rows=[]
for l,g in df.groupby("layer"): rows.append(("layer",l,",".join(g.id),round(g["mean"].mean(),1),g["mean"].max()))
for c in "STRIDE":
    g = df[df.stride.str.contains(c)]
    if len(g): rows.append(("stride",c,",".join(g.id),round(g["mean"].mean(),1),g["mean"].max()))
grp = pd.DataFrame(rows,columns=["kind","group","threats","mean_of_means","max"]); grp.to_csv("groups.csv",index=False)
print("\nGroups:"); print(grp.to_string(index=False))

# Figure: rank-probability heatmap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax = plt.subplots(figsize=(3.3,2.3))
im = ax.imshow(dist.to_numpy()*100,cmap="Greys",vmin=0,vmax=100,aspect="auto")
ax.set_xticks(range(7)); ax.set_xticklabels(range(1,8),fontsize=7)
ax.set_yticks(range(7)); ax.set_yticklabels(df.id,fontsize=7)
ax.set_xlabel("Rank under noise (1 = highest risk)",fontsize=7); ax.set_ylabel("Threat",fontsize=7)
for i in range(7):
    for k in range(7):
        v = dist.to_numpy()[i,k]*100
        if v>=1: ax.text(k,i,f"{v:.0f}",ha="center",va="center",fontsize=6,color="white" if v>50 else "black")
fig.tight_layout(); fig.savefig("../images/rankdist.pdf"); print("figure saved")
