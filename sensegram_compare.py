#!/usr/bin/env python3
"""
sensegram_compare.py -- SSR vs SenseGram on the same embedding and the same tests.

SenseGram (Pelevina et al. 2016; github.com/uhh-lt/sensegram), reimplemented on the input
embedding with its published defaults (train.py, word_sense_induction.py, build_sense_vectors):
  sg2016  ego network = the N = 200 nearest neighbors of the word (node weight = cosine to it);
          edges: each node's own global top-200 neighbors that lie in the ego network, top n = 200,
          weighted by cosine; Chinese Whispers (weighting "top", 20 iterations); clusters with fewer
          than 5 words dropped; sense vector = cosine-weighted mean of a cluster's 20 words closest
          to the word ("score" weights, "sum" norm). The number of senses comes out of the clustering.
  egvi    the later ego-graph induction of the same repository (egvi/induction.py, Logacheva et al.
          2020), topn = 50: nodes = neighbors that form "anti-pairs" (b = top-1 of most_similar(ego - a)
          is itself a neighbor); edges = each node's top-50 neighbors among the nodes, anti-pairs
          removed; Chinese Whispers as above; sense vectors pooled as in sg2016, no size filter.
SSR (for reference): K = 50 neighbors, spectral partition into the supplied k; also "ssr_k=<variant>",
SSR given the number of senses that SenseGram variant returned for the same word (the same budget of
sense vectors, so neither side gets more guesses).

Test 1 (--test pseudo): pools with a known number of senses
  src      monosemous source nouns (k = 1)
  pw2_a    two unrelated monosemous nouns mixed as a*u1 + (1-a)*u2, a = 0.5 .. 0.8 (k = 2)
  pw3      three nouns mixed equally (k = 3)
  Reported per method: the number of senses it returns (k-hat), and whether each source is
  recovered: some sense vector has that source as its nearest among {the sources + 20 unrelated
  decoy nouns}. The decoy rate (a decoy chosen in that way) is the chance level, so the lift is
  "recovered - decoy". A method that returns many senses gets more chances; the decoys correct that.
Test 2 (--export-json): sense vectors of the list words, for synset_recovery.py --senses FILE
  (the WordNet gold-standard test with swap and random nulls).

Usage (repository root; needs chinese-whispers and networkx):
  python sensegram_compare.py --embedding glove.6B.100d.txt --test pseudo --csv sgc_100d.csv [--part 0/4]
  python sensegram_compare.py --analyze sgc_100d.csv[,part2.csv,...]
  python sensegram_compare.py --embedding glove.6B.100d.txt --export-json sg2016_100d.json --method sg2016
  python synset_recovery.py --embedding glove.6B.100d.txt --gold data/polysemous_494words_gold.tsv \
      --levels 0,1,2 --senses sg2016_100d.json --csv sr_sg2016_100d.csv
"""
import argparse
import csv
import json
import sys

import numpy as np

from io_utils import Emb, _unit_rows
from adaptive_k import load_raw, cluster, unit
from mono_vs_poly_k import strict_mono


# ------------------------------------------------------------------ helpers
def top_idx(sims, n, exclude=()):
    sims = sims.copy()
    for i in exclude:
        sims[i] = -np.inf
    idx = np.argpartition(-sims, n)[:n]
    return idx[np.argsort(-sims[idx])]


def chinese_whispers_clusters(nodes, edges, seed):
    """nodes: list of ids; edges: list of (a, b, w). Returns list of node-id lists (largest first)."""
    from networkx import Graph
    from chinese_whispers import chinese_whispers, aggregate_clusters
    G = Graph()
    G.add_nodes_from(nodes)
    G.add_weighted_edges_from(edges)
    chinese_whispers(G, weighting="top", iterations=20, seed=seed)
    cl = [sorted(c) for c in aggregate_clusters(G).values()]
    return sorted(cl, key=len, reverse=True)


def pool_sense_vectors(emb, ego_vec, clusters, max_words=20):
    out = []
    for c in clusters:
        c = np.array(c)
        s = emb.M[c] @ ego_vec
        o = np.argsort(-s)[:max_words]
        w = np.maximum(s[o], 1e-6)
        out.append(unit((w[:, None] * emb.M[c[o]]).sum(0)[None])[0])
    return out


# ------------------------------------------------------------------ SenseGram variants
def sg2016(emb, ego_vec, exclude, seed=0, N=200, n=200, min_size=5, max_words=20):
    ex = [emb.index[w] for w in exclude if w in emb.index]
    nodes = top_idx(emb.M @ ego_vec, N, ex)
    node_set = set(nodes.tolist())
    S = emb.M[nodes] @ emb.M.T                                   # each node's global similarities
    edges = []
    for r, srow in zip(nodes, S):
        nb = top_idx(srow, N, [r])                               # the node's own top-N (global)
        inside = [(srow[j], j) for j in nb if j in node_set][:n]
        edges += [(int(r), int(j), float(w)) for w, j in inside]
    cl = chinese_whispers_clusters(nodes.tolist(), edges, seed)
    cl = [c for c in cl if len(c) >= min_size]
    return pool_sense_vectors(emb, ego_vec, cl, max_words), cl


def egvi(emb, ego_vec, exclude, seed=0, topn=50, max_words=20):
    ex = [emb.index[w] for w in exclude if w in emb.index]
    nns = top_idx(emb.M @ ego_vec, topn, ex)
    nn_set = set(nns.tolist())
    pairs = set()
    for a in nns:
        q = unit((ego_vec - emb.M[a])[None])[0]                  # gensim most_similar(pos=[ego], neg=[a])
        b = int(top_idx(emb.M @ q, 1, ex + [int(a)])[0])
        if b in nn_set and b != a:
            pairs.add(tuple(sorted((int(a), b))))
    nodes = sorted({x for p in pairs for x in p})
    if not nodes:
        return [], []
    node_set = set(nodes)
    S = emb.M[nodes] @ emb.M.T
    edges = []
    for r, srow in zip(nodes, S):
        nb = top_idx(srow, topn, [r])
        inside = [(srow[j], j) for j in nb if j in node_set][:topn]
        edges += [(r, int(j), float(w)) for w, j in inside if tuple(sorted((r, int(j)))) not in pairs]
    cl = chinese_whispers_clusters(nodes, edges, seed)
    return pool_sense_vectors(emb, ego_vec, cl, max_words), cl


def ssr(emb, ego_vec, exclude, k, K=50, method="spectral"):
    ex = [emb.index[w] for w in exclude if w in emb.index]
    idx = top_idx(emb.M @ ego_vec, K, ex)
    V = emb.M[idx]
    lab = cluster(V, k, method)
    return [unit(V[lab == i].mean(0)[None])[0] for i in range(k) if np.any(lab == i)], None


# ------------------------------------------------------------------ test 1
def unrelated(emb, idx, rng, n, max_cos=0.15, tries=300):
    for _ in range(tries):
        c = list(rng.choice(idx, n, replace=False))
        G = emb.M[c] @ emb.M[c].T
        if np.all(G[np.triu_indices(n, 1)] <= max_cos):
            return c
    return None


def recovered(svecs, sources, decoys, emb):
    """For each source: does some sense vector pick it as nearest among sources + decoys?
    Also the mean rate at which a single decoy is picked (chance level)."""
    cand = list(sources) + list(decoys)
    C = emb.M[cand]
    picks = set(int(np.argmax(C @ v)) for v in svecs) if len(svecs) else set()
    src = [int(i in picks) for i in range(len(sources))]
    dec = np.mean([int(len(sources) + j in picks) for j in range(len(decoys))])
    return src, float(dec)


def test_pseudo(args, emb, wn, rng):
    cand = [i for i in range(1000, min(30000, len(emb.words)))
            if (w := emb.words[i]).isalpha() and w.islower() and len(w) >= 3 and strict_mono(w, wn)]
    print(f"{len(cand)} monosemous candidates")
    items = []
    for _ in range(args.pseudo):
        s = unrelated(emb, cand, rng, 1)
        items.append(("src", s, [1.0]))
    for a in (0.5, 0.6, 0.7, 0.8):
        for _ in range(args.pseudo):
            s = unrelated(emb, cand, rng, 2)
            if s:
                items.append((f"pw2_{a}", s, [a, 1 - a]))
    for _ in range(args.pseudo):
        s = unrelated(emb, cand, rng, 3)
        if s:
            items.append(("pw3", s, [1 / 3] * 3))
    if args.part:
        i, m = (int(t) for t in args.part.split("/"))
        items = items[i::m]
    rows = []
    for n_it, (g, src, wts) in enumerate(items, 1):
        p = unit(sum(w * emb.M[s] for w, s in zip(wts, src))[None])[0]
        names = [emb.words[s] for s in src]
        pool = [i for i in cand if i not in src]
        dec = list(rng.choice(pool, 20, replace=False))
        k = len(src)
        res = {"sg2016": sg2016(emb, p, names, seed=args.seed)[0],
               "egvi": egvi(emb, p, names, seed=args.seed)[0]}
        res["ssr"] = ssr(emb, p, names, k)[0]
        res["ssr_k200"] = ssr(emb, p, names, k, K=200)[0]
        # SSR given the same number of senses as each SenseGram variant returned (same budget of guesses)
        res["ssr_k=sg2016"] = ssr(emb, p, names, max(len(res["sg2016"]), 1))[0]
        res["ssr_k=egvi"] = ssr(emb, p, names, max(len(res["egvi"]), 1))[0]
        for meth, sv in res.items():
            got, d = recovered(sv, src, dec, emb)
            rows.append(dict(group=g, item="+".join(names), k_true=k, method=meth, k_hat=len(sv),
                             rec_major=got[0], rec_minor=got[-1] if k > 1 else np.nan,
                             rec_all=int(all(got)), n_rec=sum(got), decoy=d))
        if n_it % 50 == 0:
            print(f"  {n_it}/{len(items)}", flush=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {args.csv}")


def analyze(path):
    import pandas as pd
    d = pd.concat([pd.read_csv(p) for p in path.split(",")])
    order = ["src", "pw2_0.5", "pw2_0.6", "pw2_0.7", "pw2_0.8", "pw3"]
    meths = ["ssr", "sg2016", "ssr_k=sg2016", "egvi", "ssr_k=egvi"]
    print(f"\n{path}: {d.item.nunique()} pools")
    print("\n[a] number of senses returned (SSR is given the true k): mean, and share with k-hat = 1 / 2 / 3 / 4+")
    for g in order:
        x = d[d.group == g]
        if x.empty:
            continue
        line = f"  {g:8s} (k={x.k_true.iloc[0]})"
        for m in ("sg2016", "egvi"):
            k = x[x.method == m].k_hat
            line += (f" | {m}: mean {k.mean():.1f}, " +
                     "/".join(f"{np.mean(np.minimum(k, 4) == j):.2f}" for j in (1, 2, 3, 4)))
        print(line)
    print("\n[b] sources recovered beyond decoys (recovered - decoy rate)")
    for g in order[1:]:
        x = d[d.group == g]
        if x.empty:
            continue
        line = f"  {g:8s}"
        for m in meths:
            y = x[x.method == m]
            if g == "pw3":
                line += f" | {m}: {y.n_rec.mean() / 3 - y.decoy.mean():+.2f} (all 3: {y.rec_all.mean():.2f})"
            else:
                line += f" | {m}: minor {y.rec_minor.mean() - y.decoy.mean():+.2f} (both {y.rec_all.mean():.2f})"
        print(line)
    x = d[d.group == "src"]
    print("  src      " + " | ".join(f"{m}: source {x[x.method == m].rec_major.mean():.2f}, decoy "
                                    f"{x[x.method == m].decoy.mean():.3f}" for m in meths))


# ------------------------------------------------------------------ test 2
def export_json(args, emb):
    words = []
    with open(args.words, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            w = r["word"].strip().lower()
            if w in emb.index and w not in words:
                words.append(w)
    out, ks = {}, []
    for w in words:
        e = emb.M[emb.index[w]]
        if args.method in ("sg2016", "egvi"):
            sv, _ = (sg2016 if args.method == "sg2016" else egvi)(emb, e, [w], seed=args.seed)
        else:                                        # ssr_k=<variant>: SSR with that variant's sense count
            ref = (sg2016 if args.method.endswith("sg2016") else egvi)(emb, e, [w], seed=args.seed)[0]
            sv, _ = ssr(emb, e, [w], max(len(ref), 1))
        if not sv:                                   # no cluster survived: fall back to the word vector
            sv = [emb.M[emb.index[w]]]
        out[w] = {str(i + 1): [round(float(x), 5) for x in v] for i, v in enumerate(sv)}
        ks.append(len(sv))
    json.dump(out, open(args.export_json, "w"))
    ks = np.array(ks)
    print(f"{args.method}: {len(words)} words; senses per word mean {ks.mean():.2f}, "
          f"k=1 {np.mean(ks == 1):.2f}, k=2 {np.mean(ks == 2):.2f}, k>=3 {np.mean(ks >= 3):.2f}; wrote {args.export_json}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding")
    ap.add_argument("--max-words", type=int, default=60000)
    ap.add_argument("--test", choices=["pseudo"])
    ap.add_argument("--pseudo", type=int, default=100, help="pools per group")
    ap.add_argument("--part", default=None)
    ap.add_argument("--csv")
    ap.add_argument("--analyze", default=None)
    ap.add_argument("--export-json", default=None)
    ap.add_argument("--method", choices=["sg2016", "egvi", "ssr_k=sg2016", "ssr_k=egvi"], default="sg2016")
    ap.add_argument("--words", default="data/polysemous_300words.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze)
        return 0
    words, R = load_raw(args.embedding, args.max_words)
    emb = Emb(words, _unit_rows(R))
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    if args.export_json:
        export_json(args, emb)
    elif args.test == "pseudo":
        from nltk.corpus import wordnet as wn
        try:
            wn.synsets("dog")
        except LookupError:
            import nltk; nltk.download("wordnet", quiet=True)
        test_pseudo(args, emb, wn, rng)
    return 0


if __name__ == "__main__":
    sys.exit(main())
