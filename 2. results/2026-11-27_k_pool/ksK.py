import sys, numpy as np
sys.path.insert(0,'.')
from k_signatures import load_parts
H=sys.argv[1]
for d in [100,300]:
  for K in [50,100,200]:
    fs=[f"{H}/ks{d}_{i}.npz" for i in range(4)] if K==50 else [f"{H}/ksK{K}_{d}_{i}.npz" for i in range(8)]
    Z=load_parts(",".join(fs)); g=Z['meta_group']; kt=Z['meta_k_true'].astype(int)
    out=f"{d}d K={K:3d}"
    for c,nm in [('k_silh','silh'),('k_egn','egn'),('k_gap','gap'),('k_eig','eig')]:
        kh=Z['meta_'+c].astype(int)
        m=g=='mono'; p=g=='poly'
        out+=f" | {nm}: mono k>=2 {np.mean(kh[m]>=2):.2f}, mono mean {kh[m].mean():.1f}, poly mean {kh[p].mean():.1f}, poly >gold {np.mean(kh[p]>kt[p]):.2f} <gold {np.mean(kh[p]<kt[p]):.2f}, pw2.5 ok {np.mean(kh[g=='pw2_0.5']==2):.2f}, pw2.7 ok {np.mean(kh[g=='pw2_0.7']==2):.2f}, pw3 ok {np.mean(kh[g=='pw3']==3):.2f}"
    print(out.replace(" | ","\n   "))
