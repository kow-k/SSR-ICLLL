# post hoc: mass-weighted count readouts on saved subsense vectors (not in the pre-set design)
# usage (repo root): python sg_mass.py "2. results/2026-12-02_subsense_global/sg_200d.npz"
import sys, numpy as np
NPZ = sys.argv[1]
sys.argv=[sys.argv[0]]
from subsense_global import represent, global_labels, auc
from scipy.stats import spearmanr, rankdata
Z=dict(np.load(NPZ))
g=Z['meta_group']; nw=len(g)
def partial(x,y,z):
    r=[rankdata(v) for v in (x,y,z)]
    b=np.c_[np.ones(nw if False else len(z)),r[2]]
    res=lambda a:a-b@np.linalg.lstsq(b,a,rcond=None)[0]
    return np.corrcoef(res(r[0]),res(r[1]))[0,1]
print("part rep meth C readout | src pw50 pw70 mono poly | auc50 auc70 aucPM | rho_gold partial_nsyn")
for p in ("fix6","rand6"):
    X=represent(Z,p,"raw"); word=Z[f"{p}_word"]; size=Z[f"{p}_size"].astype(float)
    for meth in ("agglo","kmeans"):
        L=global_labels(X,meth,(50,100,200,500),0)
        for C,lab in L.items():
            M=np.zeros((nw,C)); np.add.at(M,(word,lab),size); M/=M.sum(1,keepdims=True)
            for name,k in (("expH",np.exp(-(np.where(M>0,M*np.log(M+1e-12),0)).sum(1))),("n>=.2",(M>=.2).sum(1))):
                s=(g=='sample')&(Z['meta_nsyn'].astype(int)>0)
                pc=partial(k[s],np.log(Z['meta_nsyn'][s].astype(float)),np.log(Z['meta_rank'][s].astype(float)))
                pm=g=='poly'
                print(p,"raw",meth,C,name,"|"," ".join(f"{k[g==t].mean():.2f}" for t in ("src","pw50","pw70","mono","poly")),"|",
                      f"{auc(k[g=='pw50'],k[g=='src']):.3f} {auc(k[g=='pw70'],k[g=='src']):.3f} {auc(k[g=='poly'],k[g=='mono']):.3f} |",
                      f"{spearmanr(k[pm],Z['meta_k_true'][pm].astype(float))[0]:.3f} {pc:.3f}", flush=True)
