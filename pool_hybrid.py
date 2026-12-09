#!/usr/bin/env python3
"""
pool_hybrid.py -- SenseGram's pool construction + SSR's partition (k supplied).

egvi (SenseGram, Logacheva et al. 2020) takes the word's top-50 neighbors and, for each neighbor a,
the word b = top-1 of most_similar(ego - a). A pair (a, b) is kept when b is itself among the 50, and
egvi's graph contains only words that belong to such pairs: it FILTERS the pool. Variants tested, all
partitioned by SSR (spectral, the true k):
  ssr50        the 50 nearest neighbors (SSR as published)
  ssr200       the 200 nearest neighbors (SenseGram 2016's pool size)
  ssr_filter   egvi's node set (neighbors that have an "opposite" in the pool)
  ssr_fill     the 50 neighbors + every b found by subtraction, in the pool or not (two-stage pool)
  ssr_fillflt  egvi's node set + the b's from outside the pool (filter and fill)
  egvi         egvi itself (its own k), for reference
  ssr_expand   centroid expansion: partition the 50, add the m nearest new words to each centroid, repartition
  ssr_expand2  the same, two rounds
  ssr_size     control: as many nearest neighbors of w as ssr_expand's final pool
Tests: --test pseudo (minor source recovered beyond 20 decoys, as in sensegram_compare.py), and
--export-json METHOD for synset_recovery.py --senses (WordNet gold standard; k = gold count).
"""
import argparse, csv, json, sys
import numpy as np
from io_utils import Emb, _unit_rows
from adaptive_k import load_raw, cluster, unit
from mono_vs_poly_k import strict_mono
from sensegram_compare import top_idx, egvi, unrelated, recovered

METHODS = ["ssr50", "ssr200", "ssr_filter", "ssr_fill", "ssr_fillflt", "egvi",
           "ssr_expand", "ssr_expand2", "ssr_size", "ssr_expand6", "ssr_expand_al",
           "far1", "far2", "far1_al", "far2_al",
           "ssr100", "thr_abs", "thr_rel", "knee", "knee_fill"]
# Adaptive pools (Dec 2026): pool size follows the word's own similarity profile.
#   thr_abs   neighbors with cosine >= TAU
#   thr_rel   neighbors with cosine >= RHO * (cosine of the first neighbor)
#   knee      the knee of the sorted similarity curve (max distance below the chord), top 300
#   knee_fill the knee pool + the subtraction words from outside it (as ssr_fill)
# TAU and RHO are calibrated once (calibrate()) so that the median pool is 50 on random words that are
# neither test words nor monosemous pseudo-word sources. Pools are clipped to [MIN_POOL, MAX_POOL].
CAL = {}
MIN_POOL, MAX_POOL = 20, 300
EXPAND_M = 10


def expand_pool(emb, ego, ex, k, m=EXPAND_M, rounds=1, method="spectral", far=None):
    """Pseudo-relevance feedback on the pool: partition, then add each centroid's m nearest new words."""
    idx = [int(i) for i in top_idx(emb.M @ ego, 50, ex)]
    for _ in range(rounds):
        V = emb.M[idx]
        lab = cluster(V, k, method)
        have = set(idx)
        groups = [i for i in range(k) if np.any(lab == i)]
        C = {i: unit(V[lab == i].mean(0)[None])[0] for i in groups}
        if far:   # only the `far` centroids farthest from the mean of the centroids
            mid = unit(np.mean([C[i] for i in groups], 0)[None])[0]
            groups = sorted(groups, key=lambda i: float(C[i] @ mid))[:far]
        for i in groups:
            c = C[i]
            add = [int(j) for j in top_idx(emb.M @ c, m + len(have), ex) if int(j) not in have][:m]
            have |= set(add)
        idx = idx + [j for j in have if j not in set(idx)]
    return idx


def adaptive_idx(emb, ego, ex, rule):
    top = top_idx(emb.M @ ego, MAX_POOL, ex)
    sims = emb.M[top] @ ego
    if rule == "thr_abs":
        n = int(np.sum(sims >= CAL["tau"]))
    elif rule == "thr_rel":
        n = int(np.sum(sims >= CAL["rho"] * sims[0]))
    else:  # knee
        y = (sims - sims[-1]) / max(sims[0] - sims[-1], 1e-9)
        x = np.linspace(0, 1, len(y))
        n = int(np.argmax((1 - x) - y)) + 1
    return top[:min(max(n, MIN_POOL), MAX_POOL)]


def calibrate(emb, exclude, n=500, seed=7):
    """Set TAU and RHO so that the median pool is 50 on n random words not in `exclude`."""
    rng = np.random.default_rng(seed)
    cand = [i for i in range(1000, min(30000, len(emb.words)))
            if emb.words[i].isalpha() and emb.words[i].islower() and i not in exclude]
    first, fiftieth, rel = [], [], []
    for i in rng.choice(cand, n, replace=False):
        top = top_idx(emb.M @ emb.M[i], 51, [int(i)])
        s = emb.M[top] @ emb.M[i]
        fiftieth.append(s[49]); rel.append(s[49] / s[0])
    CAL["tau"], CAL["rho"] = float(np.median(fiftieth)), float(np.median(rel))
    print(f"calibrated on {n} words: tau={CAL['tau']:.3f} rho={CAL['rho']:.3f}", file=sys.stderr)


def anti_pool(emb, ego, ex, topn=50, nns=None):
    nns = top_idx(emb.M @ ego, topn, ex) if nns is None else np.asarray(nns)
    nn_set = set(nns.tolist())
    nodes, outside = set(), set()
    for a in nns:
        q = unit((ego - emb.M[a])[None])[0]
        b = int(top_idx(emb.M @ q, 1, ex + [int(a)])[0])
        if b in nn_set and b != a:
            nodes |= {int(a), b}
        elif b not in nn_set:
            outside.add(b)
    return nns, sorted(nodes), sorted(outside)


def partition_idx(emb, idx, k):
    idx = list(dict.fromkeys(int(i) for i in idx))
    CAL["last_pool"] = len(idx)
    if len(idx) < max(k, 2) * 2:
        return []
    V = emb.M[idx]
    lab = cluster(V, k, "spectral")
    return [unit(V[lab == i].mean(0)[None])[0] for i in range(k) if np.any(lab == i)]


def senses(emb, ego, names, k, method, seed=0):
    ex = [emb.index[w] for w in names if w in emb.index]
    if method == "ssr50":
        return partition_idx(emb, top_idx(emb.M @ ego, 50, ex), k)
    if method == "ssr200":
        return partition_idx(emb, top_idx(emb.M @ ego, 200, ex), k)
    if method == "egvi":
        return egvi(emb, ego, names, seed=seed)[0]
    if method in ("ssr_expand", "ssr_expand2", "ssr_size"):
        idx = expand_pool(emb, ego, ex, k, rounds=2 if method == "ssr_expand2" else 1)
        if method == "ssr_size":
            idx = top_idx(emb.M @ ego, len(idx), ex)
        return partition_idx(emb, idx, k)
    if method == "ssr_expand6":     # expand from 6 finer groups (microsenses), partition with true k
        return partition_idx(emb, expand_pool(emb, ego, ex, 6, m=4), k)
    if method == "ssr_expand_al":   # expand from average-link groups (keeps small groups apart)
        return partition_idx(emb, expand_pool(emb, ego, ex, k, method="agglo"), k)
    if method == "ssr100":
        return partition_idx(emb, top_idx(emb.M @ ego, 100, ex), k)
    if method in ("thr_abs", "thr_rel", "knee"):
        return partition_idx(emb, adaptive_idx(emb, ego, ex, method), k)
    if method == "knee_fill":
        base = adaptive_idx(emb, ego, ex, "knee")
        nns, _, outside = anti_pool(emb, ego, ex, nns=base)
        return partition_idx(emb, list(nns) + outside, k)
    if method.startswith("far"):    # 6 groups; expand only from the outermost 1 or 2 centroids
        f = int(method[3]); meth = "agglo" if method.endswith("_al") else "spectral"
        return partition_idx(emb, expand_pool(emb, ego, ex, 6, m=10, method=meth, far=f), k)
    nns, nodes, outside = anti_pool(emb, ego, ex)
    if method == "ssr_filter":
        return partition_idx(emb, nodes, k)
    if method == "ssr_fill":
        return partition_idx(emb, list(nns) + outside, k)
    if method == "ssr_fillflt":
        return partition_idx(emb, nodes + outside, k)
    raise ValueError(method)


def test_pseudo(args, emb, wn, rng):
    cand = [i for i in range(1000, min(30000, len(emb.words)))
            if (w := emb.words[i]).isalpha() and w.islower() and len(w) >= 3 and strict_mono(w, wn)]
    items = []
    for a in (0.5, 0.6, 0.7, 0.8):
        for _ in range(args.pseudo):
            s = unrelated(emb, cand, rng, 2)
            if s:
                items.append((a, s))
    if args.part:
        i, m = (int(t) for t in args.part.split("/"))
        items = items[i::m]
    rows = []
    for a, src in items:
        p = unit((a * emb.M[src[0]] + (1 - a) * emb.M[src[1]])[None])[0]
        names = [emb.words[s] for s in src]
        dec = list(rng.choice([i for i in cand if i not in src], 20, replace=False))
        for m in args.methods.split(","):
            sv = senses(emb, p, names, 2, m, args.seed)
            got, d = recovered(sv, src, dec, emb)
            rows.append(dict(alpha=a, item="+".join(names), method=m, k_hat=len(sv),
                             rec_minor=got[1], both=int(all(got)), decoy=d, pool=CAL.get("last_pool", 0)))
            CAL["last_pool"] = 0
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("wrote", args.csv)


def export_json(args, emb):
    k = {}
    with open(args.words, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            w = r["word"].strip().lower()
            k[w] = max(k.get(w, 0), int(float(r.get("expected_senses") or 0)))
    g = {}
    with open(args.gold, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            g[r["word"].strip().lower()] = g.get(r["word"].strip().lower(), 0) + 1
    out = {}
    for w in k:
        if w not in emb.index:
            continue
        kk = max(k[w], g.get(w, 0), 2)
        sv = senses(emb, emb.M[emb.index[w]], [w], kk, args.export_method, args.seed)
        if not sv:
            sv = [emb.M[emb.index[w]]]
        out[w] = {str(i + 1): [round(float(x), 5) for x in v] for i, v in enumerate(sv)}
    json.dump(out, open(args.export_json, "w"))
    print(f"{args.export_method}: {len(out)} words -> {args.export_json}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding")
    ap.add_argument("--max-words", type=int, default=60000)
    ap.add_argument("--test", choices=["pseudo"])
    ap.add_argument("--pseudo", type=int, default=100)
    ap.add_argument("--part")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--csv")
    ap.add_argument("--analyze")
    ap.add_argument("--export-json")
    ap.add_argument("--export-method", choices=METHODS, default="ssr_filter")
    ap.add_argument("--words", default="data/polysemous_300words.csv")
    ap.add_argument("--gold", default="data/polysemous_494words_gold.tsv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.analyze:
        import pandas as pd
        d = pd.concat([pd.read_csv(x) for x in a.analyze.split(",")])
        print(f"minor sense recovered beyond decoys (pools: {d.item.nunique()})")
        for al in sorted(d.alpha.unique()):
            x = d[d.alpha == al]
            print(f"  alpha={al}: " + " | ".join(
                f"{m} {x[x.method == m].rec_minor.mean() - x[x.method == m].decoy.mean():+.2f}"
                for m in METHODS if m in set(x.method)))
        if "pool" in d:
            print("  mean pool size: " + " | ".join(f"{m} {d[d.method == m].pool.mean():.0f}"
                                                   for m in METHODS if m in set(d.method)))
        return 0
    words, R = load_raw(a.embedding, a.max_words)
    emb = Emb(words, _unit_rows(R))
    rng = np.random.default_rng(a.seed); np.random.seed(a.seed)
    want = set(a.methods.split(",")) | {a.export_method}
    if want & {"thr_abs", "thr_rel"}:
        from nltk.corpus import wordnet as wn0
        gold = set()
        for path in (a.words,):
            with open(path, encoding="utf-8") as f:
                gold |= {r["word"].strip().lower() for r in csv.DictReader(f)}
        ex = {emb.index[w] for w in gold if w in emb.index}
        ex |= {i for i in range(1000, min(30000, len(emb.words)))
               if (w := emb.words[i]).isalpha() and w.islower() and len(w) >= 3 and strict_mono(w, wn0)}
        calibrate(emb, ex)
    if a.export_json:
        export_json(a, emb)
    else:
        from nltk.corpus import wordnet as wn
        test_pseudo(a, emb, wn, rng)
    return 0


if __name__ == "__main__":
    sys.exit(main())
