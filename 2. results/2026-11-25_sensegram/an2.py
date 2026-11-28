import sys, pandas as pd, numpy as np
from nltk.corpus import wordnet as wn
rng=np.random.default_rng(0); d=sys.argv[1]
F={'SSR (oracle k)':f'src_spectral_{d}d.csv','SenseGram 2016':f'src_sg_sg2016_{d}d.csv','SSR, k = SG2016':f'src_sg_ssr_k=sg2016_{d}d.csv','SenseGram egvi':f'src_sg_egvi_{d}d.csv','SSR, k = egvi':f'src_sg_ssr_k=egvi_{d}d.csv'}
cache={}
def cnt(w,s):
    if (w,s) not in cache: cache[(w,s)]=sum(l.count() for l in wn.synset(s).lemmas() if l.name().lower()==w)
    return cache[(w,s)]
def boot(t,col):
    g=t.groupby('word')[col].agg(['sum','count']); W=g.index.values; v=[]
    for _ in range(2000):
        m=g.loc[rng.choice(W,len(W))]; v.append(m['sum'].sum()/m['count'].sum())
    return np.percentile(v,[2.5,97.5])
D={k:pd.read_csv(v) for k,v in F.items()}
b=D['SSR (oracle k)']; b=b[b.level==1].reset_index(drop=True)
b['cnt']=[cnt(w,s) for w,s in zip(b.word,b.synset)]
b['dom']=b.groupby('word').cnt.rank(ascending=False,method='first')==1
b['multi']=b.groupby('word').synset.transform('count')>1
R={}
for k,x in D.items():
    x=x[x.level==1].reset_index(drop=True); assert (x.synset==b.synset).all(); R[k]=x
    t=b[['word','dom','multi']].copy(); t['r']=x.R_real; t['sw']=x.R_swap; t['d']=t.r-t.sw
    mu=t[t.multi]
    print(f"{k:16s} real {t.r.mean():.3f}  real-swap {t.d.mean():+.3f} {boot(t,'d').round(3)}  dominant {mu[mu.dom].r.mean():.3f}  minor {mu[~mu.dom].r.mean():.3f}")
for a,c in [('SenseGram 2016','SSR, k = SG2016'),('SenseGram egvi','SSR, k = egvi'),('SenseGram egvi','SSR (oracle k)')]:
    t=b[['word','dom','multi']].copy(); t['d']=R[a].R_real-R[c].R_real; mn=t[t.multi & ~t.dom]
    print(f"  {a} - {c}: {t.d.mean():+.4f} {boot(t,'d').round(3)}; minor senses {mn.d.mean():+.4f} {boot(mn,'d').round(3)}")
