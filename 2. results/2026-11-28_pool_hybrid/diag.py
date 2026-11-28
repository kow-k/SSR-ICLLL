import sys, numpy as np
sys.path.insert(0, ".")
from io_utils import Emb, _unit_rows
from adaptive_k import load_raw, unit
from pool_hybrid import expand_pool, anti_pool
from sensegram_compare import top_idx
from mono_vs_poly_k import strict_mono
from nltk.corpus import wordnet as wn
w, R = load_raw(sys.argv[1], 60000); emb = Emb(w, _unit_rows(R)); rng = np.random.default_rng(1)
cand = [i for i in range(1000, 30000) if (x := emb.words[i]).isalpha() and x.islower() and len(x) >= 3 and strict_mono(x, wn)]
for a in (0.6, 0.7):
    out = {k: [] for k in ("50", "expand", "expand6", "expand_al", "fill")}
    for _ in range(40):
        s = rng.choice(cand, 2, replace=False)
        p = unit((a * emb.M[s[0]] + (1 - a) * emb.M[s[1]])[None])[0]
        ex = list(s)
        def share(idx):
            idx = list(idx); V = emb.M[idx]
            return np.mean(V @ emb.M[s[1]] > V @ emb.M[s[0]]), len(idx)
        out["50"].append(share(top_idx(emb.M @ p, 50, ex)))
        out["expand"].append(share(expand_pool(emb, p, ex, 2)))
        out["expand6"].append(share(expand_pool(emb, p, ex, 6, m=4)))
        out["expand_al"].append(share(expand_pool(emb, p, ex, 2, method="agglo")))
        n, _, o = anti_pool(emb, p, ex); out["fill"].append(share(list(n) + o))
    print(a, {k: (round(np.mean([x[0] for x in v]), 3), round(np.mean([x[1] for x in v]), 1)) for k, v in out.items()})
