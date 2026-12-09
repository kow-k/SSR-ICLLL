#!/usr/bin/env python3
"""
subsense_global.py -- count senses by clustering ALL words' subsense vectors together.

Idea (Kow, Dec 2 2026): over-partition each word's neighbor pool, collect every group centroid
("subsense vector") of every word into one set E_sub, cluster E_sub globally, and see what
groupings come out. Facet groups of one sense should fall into the same global cluster,
different senses into different ones, so a word's sense count is read as
    k_eff(w) = number of distinct global clusters that w's subsense vectors land in.
The external information the count needs comes from the other words' groups.

Per word (pool = K nearest neighbors of the word vector, the word itself excluded):
  fix6    SSR spectral partition with k = 6 (over-partition)
  silh    SSR spectral partition, k in 2..7 chosen by cosine silhouette
  rand6   null: the fix6 labels randomly permuted over the pool (same group sizes)
Subsense vector = unit centroid of a group.

Representations of E_sub before global clustering:
  raw     centroids after removing the vocabulary mean and its top D principal components
          (all-but-the-top, Mu & Viswanath 2018), re-normalized
  resid   centroid minus the word's pool mean (what separates the group from the word's other
          groups), re-normalized -- a contrast direction, close in spirit to Arora's atoms
Global clustering: average-link (cosine) and k-means, cut at C clusters for several C.

Word sets (the source words of a pseudo-word are excluded from its pool):
  poly    gold polysemous words (k_gold = max(gold rows, expected_senses))
  mono    strictly monosemous nouns, frequency-rank matched 1:1 to poly
  src     monosemous pseudo-word sources (true count 1)
  pw50 / pw70   two-sense pseudo-words a*u1 + (1-a)*u2, a = 0.5 / 0.7 (true count 2); their
          sources are added to "src" so that their subsenses are in E_sub too
  sample  N words drawn evenly over log-frequency bands of the vocabulary (WordNet lemmas)

Readouts per (partition, representation, method, C):
  same-word share   mean fraction of a subsense's cluster mates that come from the same word
                    (high = the global clustering groups by word, not by sense)
  k_eff             AUC pw50 vs src, pw70 vs src, poly vs mono; Spearman(k_eff, k_gold) in poly;
                    Spearman(k_eff, #WordNet synsets) in sample; same for log rank (frequency confound)
  source hits       pseudo-words: share whose clusters include a cluster of source 1 / 2 / both,
                    minus the same share for swapped (another pair's) sources
  lexname NMI       NMI of global clusters vs the WordNet lexicographer file over the subsenses
                    of monosemous words (mono + src)

Usage:
  python subsense_global.py --embedding glove.6B.200d.txt --out sg_200d       # compute + analyze
  python subsense_global.py --load sg_200d.npz --out sg_200d                    # re-analyze
Writes <out>.npz (subsense vectors), <out>_summary.csv, <out>_words.csv, <out>_clusters_*.tsv.
"""
import argparse
import csv
import sys
import time

import numpy as np

KMAX = 7
CUTS = (50, 100, 200, 500, 1000)


# ------------------------------------------------------------------ embedding
def unit_rows(A):
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-10)


def load_embedding(path, max_words):
    if path.endswith(".npz"):
        z = np.load(path)
        return [str(w) for w in z["words"][:max_words]], unit_rows(z["M"][:max_words].astype(np.float32))
    import gzip
    with open(path, "rb") as raw:
        gz = raw.read(2) == b"\x1f\x8b"
    words, rows = [], []
    with (gzip.open if gz else open)(path, "rt", encoding="utf8", errors="replace") as f:
        first = f.readline().rstrip().split(" ")
        if not (len(first) == 2 and all(t.isdigit() for t in first)):
            f.seek(0)
        for line in f:
            p = line.rstrip().split(" ")
            if len(p) < 3:
                continue
            words.append(p[0]); rows.append(np.asarray(p[1:], dtype=np.float32))
            if len(words) >= max_words:
                break
    return words, unit_rows(np.vstack(rows))


# ------------------------------------------------------------------ SSR partition
def ssr_partition(V, k):
    from sense_explorer.spectral import spectral_clustering
    lab, _ = spectral_clustering(V, k=k)
    return np.asarray(lab, dtype=int)


def silhouette_k(V, kmax):
    from sklearn.metrics import silhouette_score
    best = (-2, None, None)
    for k in range(2, kmax + 1):
        lab = ssr_partition(V, k)
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(V, lab, metric="cosine")
        if s > best[0]:
            best = (s, k, lab)
    return best[2]


# ------------------------------------------------------------------ word sets
def strict_mono(w, wn):
    if wn.morphy(w, "n") != w:
        return False
    S = wn.synsets(w)
    return (len(S) == 1 and S[0].pos() == "n" and not S[0].instance_hypernyms()
            and sum(l.count() for l in S[0].lemmas() if l.name().lower() == w) >= 1)


def load_gold(path_gold, path_words):
    exp = {}
    with open(path_words, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            w = r["word"].strip().lower().split("_")[0]
            try:
                e = int(float(r.get("expected_senses") or 0))
            except ValueError:
                e = 0
            exp[w] = max(exp.get(w, 0), e)
    rows = {}
    with open(path_gold, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t" if path_gold.endswith((".tsv", ".txt")) else ","):
            w = r["word"].strip().lower()
            rows[w] = rows.get(w, 0) + 1
    return {w: max(n, exp.get(w, 0)) for w, n in rows.items()}


def build_items(words, M, index, wn, args, rng):
    gold = load_gold(args.gold, args.words)
    poly = [w for w in gold if w in index and gold[w] >= 2]
    lem = set(wn.all_lemma_names())
    ok = lambda w: w.isalpha() and w.islower() and len(w) >= 3 and w in lem
    cand = [i for i in range(100, len(words)) if ok(words[i]) and words[i] not in gold
            and strict_mono(words[i], wn)]
    free, mono = sorted(cand), []
    for w in sorted(poly, key=lambda x: index[x]):
        j = min(range(len(free)), key=lambda t: abs(free[t] - index[w]))
        mono.append(words[free.pop(j)])
    used = set(poly) | set(mono)
    src_pool = [i for i in free if 1000 <= i <= 30000 and words[i] not in used]

    def unrelated(n):
        for _ in range(500):
            c = list(rng.choice(src_pool, n, replace=False))
            if any(words[i] in used for i in c):
                continue
            G = M[c] @ M[c].T
            if np.all(G[np.triu_indices(n, 1)] <= 0.15):
                return c
        raise RuntimeError("no unrelated pair found")

    items = []      # dict(group, label, vec, exclude, k_true, nsyn, rank, src)
    for w in poly:
        items.append(dict(group="poly", label=w, vec=M[index[w]], excl=(w,), k_true=gold[w], rank=index[w]))
    for w in mono:
        items.append(dict(group="mono", label=w, vec=M[index[w]], excl=(w,), k_true=1, rank=index[w]))
    srcs = []
    for a, tag in ((0.5, "pw50"), (0.7, "pw70")):
        for _ in range(args.pseudo):
            i1, i2 = unrelated(2)
            used |= {words[i1], words[i2]}
            v = M[i1] * a + M[i2] * (1 - a)
            items.append(dict(group=tag, label=f"{words[i1]}+{words[i2]}", vec=v / np.linalg.norm(v),
                              excl=(words[i1], words[i2]), k_true=2, rank=min(i1, i2),
                              src=(words[i1], words[i2])))
            srcs += [i1, i2]
    for i in srcs:
        items.append(dict(group="src", label=words[i], vec=M[i], excl=(words[i],), k_true=1, rank=i))
    # sample: evenly over log-frequency bands
    lo, hi, nb = 200, len(words), 10
    edges = np.unique(np.round(np.geomspace(lo, hi, nb + 1)).astype(int))
    per = args.sample // (len(edges) - 1)
    for b in range(len(edges) - 1):
        band = [i for i in range(edges[b], edges[b + 1]) if ok(words[i]) and words[i] not in used]
        for i in rng.choice(band, min(per, len(band)), replace=False):
            items.append(dict(group="sample", label=words[i], vec=M[i], excl=(words[i],), k_true=-1, rank=int(i)))
            used.add(words[i])
    for it in items:
        it["nsyn"] = len(wn.synsets(it["label"])) if it["group"] != "pw50" and it["group"] != "pw70" else -1
        if it["group"] in ("mono", "src"):
            it["lexname"] = wn.synsets(it["label"])[0].lexname()
    return items


# ------------------------------------------------------------------ compute subsense vectors
def compute(args):
    from nltk.corpus import wordnet as wn
    words, M = load_embedding(args.embedding, args.max_words)
    index = {w: i for i, w in enumerate(words)}
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    items = build_items(words, M, index, wn, args, rng)
    from collections import Counter
    print(f"loaded {len(words)} x {M.shape[1]}d; items: {dict(Counter(it['group'] for it in items))}", flush=True)
    rows = {p: [] for p in ("fix6", "silh", "rand6")}
    t0 = time.time()
    for n, it in enumerate(items):
        sims = M @ it["vec"]
        for w in it["excl"]:
            sims[index[w]] = -np.inf
        idx = np.argpartition(-sims, args.topk)[:args.topk]
        V = M[idx]
        mu = V.mean(0)
        labs = {"fix6": ssr_partition(V, 6)}
        labs["silh"] = silhouette_k(V, KMAX)
        labs["rand6"] = rng.permutation(labs["fix6"])
        for p, lab in labs.items():
            for j in np.unique(lab):
                g = V[lab == j]
                c = g.mean(0)
                rows[p].append((n, int(j), len(g), c / np.linalg.norm(c), c - mu))
        if n % 500 == 0:
            print(f"  {n}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
    meta = {k: np.array([it.get(k, "") if k in ("group", "label", "lexname") else it.get(k, -1) for it in items])
            for k in ("group", "label", "k_true", "nsyn", "rank", "lexname")}
    srcpair = np.array(["|".join(it.get("src", ())) for it in items])
    out = dict(vocab_mean=M.mean(0), vocab_pcs=pcs(M, args.pcs), srcpair=srcpair,
               **{f"meta_{k}": v for k, v in meta.items()})
    for p, r in rows.items():
        out[f"{p}_word"] = np.array([x[0] for x in r]); out[f"{p}_grp"] = np.array([x[1] for x in r])
        out[f"{p}_size"] = np.array([x[2] for x in r])
        out[f"{p}_cent"] = np.vstack([x[3] for x in r]).astype(np.float32)
        out[f"{p}_res"] = np.vstack([x[4] for x in r]).astype(np.float32)
    np.savez_compressed(args.out + ".npz", **out)
    print(f"saved {args.out}.npz", flush=True)
    return dict(np.load(args.out + ".npz", allow_pickle=False)), words, M


def pcs(M, D):
    X = M - M.mean(0)
    _, _, Vt = np.linalg.svd(X[np.random.default_rng(0).choice(len(X), min(20000, len(X)), replace=False)],
                             full_matrices=False)
    return Vt[:D]


# ------------------------------------------------------------------ analysis
def represent(Z, p, rep):
    if rep == "raw":
        X = Z[f"{p}_cent"] - Z["vocab_mean"]
        P = Z["vocab_pcs"]
        X = X - (X @ P.T) @ P
    else:
        X = Z[f"{p}_res"]
    return unit_rows(X.astype(np.float64))


def global_labels(X, method, cuts, seed):
    out = {}
    if method == "agglo":
        from scipy.cluster.hierarchy import linkage, fcluster
        L = linkage(X, method="average", metric="cosine")
        for C in cuts:
            out[C] = fcluster(L, C, criterion="maxclust") - 1
    else:
        from sklearn.cluster import KMeans
        for C in cuts:
            out[C] = KMeans(C, n_init=1, random_state=seed, max_iter=100).fit_predict(X)
    return out


def auc(pos, neg):
    from scipy.stats import rankdata
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def readouts(Z, p, lab):
    from scipy.stats import spearmanr
    from sklearn.metrics import normalized_mutual_info_score as nmi
    word = Z[f"{p}_word"]
    g, nw = Z["meta_group"], len(Z["meta_group"])
    # same-word share
    pair = word.astype(np.int64) * 100000 + lab
    _, inv_wc, cnt_wc = np.unique(pair, return_inverse=True, return_counts=True)
    cnt_c = np.bincount(lab)
    mates = cnt_c[lab] - 1
    same = cnt_wc[inv_wc] - 1
    sws = float(np.mean(same[mates > 0] / mates[mates > 0])) if np.any(mates > 0) else np.nan
    # k_eff, k_groups
    keff = np.zeros(nw, int); kgrp = np.bincount(word, minlength=nw)
    for w, c in set(zip(word.tolist(), lab.tolist())):
        keff[w] += 1
    r = dict(same_word=sws, largest=float(cnt_c.max() / len(lab)),
             keff_src=keff[g == "src"].mean(), keff_pw50=keff[g == "pw50"].mean(), keff_pw70=keff[g == "pw70"].mean(),
             keff_mono=keff[g == "mono"].mean(), keff_poly=keff[g == "poly"].mean(),
             auc_pw50_src=auc(keff[g == "pw50"], keff[g == "src"]),
             auc_pw70_src=auc(keff[g == "pw70"], keff[g == "src"]),
             auc_poly_mono=auc(keff[g == "poly"], keff[g == "mono"]))
    pm = g == "poly"
    r["rho_poly_gold"] = spearmanr(keff[pm], Z["meta_k_true"][pm].astype(float))[0]
    sm = (g == "sample") & (Z["meta_nsyn"].astype(int) > 0)
    r["rho_sample_nsyn"] = spearmanr(keff[sm], np.log(Z["meta_nsyn"][sm].astype(float)))[0]
    r["rho_sample_rank"] = spearmanr(keff[sm], np.log(Z["meta_rank"][sm].astype(float)))[0]
    r["rho_nsyn_rank"] = spearmanr(np.log(Z["meta_nsyn"][sm].astype(float)), np.log(Z["meta_rank"][sm].astype(float)))[0]
    # source hits
    labs_of = {}
    for w, c in zip(word.tolist(), lab.tolist()):
        labs_of.setdefault(w, set()).add(c)
    lbl = Z["meta_label"]
    src_i = {lbl[i]: i for i in np.where(g == "src")[0]}
    for tag in ("pw50", "pw70"):
        P = np.where(g == tag)[0]
        pairs = [tuple(Z["srcpair"][i].split("|")) for i in P]
        def hits(order):
            h1 = h2 = hb = 0
            for i, (a, b) in zip(P, order):
                c = labs_of[i]
                x1 = bool(c & labs_of[src_i[a]]); x2 = bool(c & labs_of[src_i[b]])
                h1 += x1; h2 += x2; hb += x1 and x2
            return np.array([h1, h2, hb]) / len(P)
        real = hits(pairs)
        sw = hits(pairs[1:] + pairs[:1])
        r[f"{tag}_hit1"], r[f"{tag}_hit2"], r[f"{tag}_both"] = real
        r[f"{tag}_both_swap"] = sw[2]
    # lexname NMI over mono + src subsenses
    lex = Z["meta_lexname"][word]
    m = np.isin(g[word], ["mono", "src"])
    r["nmi_lex"] = nmi(lex[m], lab[m])
    return r, keff, kgrp


def cluster_dump(path, Z, p, rep, X, lab, words, M, top=8, members=12):
    word = Z[f"{p}_word"]; lbl = Z["meta_label"]; g = Z["meta_group"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("cluster\tsize\tn_words\tnearest_vocab\tmembers\n")
        for c in np.argsort(-np.bincount(lab)):
            idx = np.where(lab == c)[0]
            if len(idx) == 0:
                continue
            d = X[idx].mean(0)
            sims = M @ d                         # M: ABTT'd vocabulary for raw, plain unit vocabulary for resid
            nv = [words[j] for j in np.argsort(-sims)[:top]]
            mem = [f"{lbl[word[i]]}#{Z[f'{p}_grp'][i]}({g[word[i]]})" for i in idx[:members]]
            f.write(f"{c}\t{len(idx)}\t{len(set(word[idx]))}\t{' '.join(nv)}\t{' '.join(mem)}\n")


def analyze(Z, words, M, args):
    summary = []
    Mabtt = None
    if M is not None:
        X = M - Z["vocab_mean"]; P = Z["vocab_pcs"]
        Mabtt = unit_rows(X - (X @ P.T) @ P)
    wordrows = {}
    for p in args.partitions:
        for rep in ("raw", "resid"):
            X = represent(Z, p, rep)
            for method in args.methods:
                t0 = time.time()
                labs = global_labels(X, method, CUTS, args.seed)
                for C, lab in labs.items():
                    r, keff, kgrp = readouts(Z, p, lab)
                    summary.append(dict(partition=p, rep=rep, method=method, C=C, n_sub=len(lab), **r))
                    wordrows[(p, rep, method, C)] = keff
                    if words is not None and C == args.dump_cut and p == "fix6":
                        cluster_dump(f"{args.out}_clusters_{p}_{rep}_{method}_C{C}.tsv", Z, p, rep, X, lab,
                                     words, Mabtt if rep == "raw" else M)
                print(f"  {p:5s} {rep:5s} {method:6s} done {time.time() - t0:.0f}s", flush=True)
    keys = list(summary[0].keys())
    with open(args.out + "_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(summary)
    with open(args.out + "_words.csv", "w", newline="") as f:
        cols = list(wordrows)
        w = csv.writer(f)
        w.writerow(["group", "label", "k_true", "nsyn", "rank"] + ["/".join(map(str, c)) for c in cols])
        for i in range(len(Z["meta_group"])):
            w.writerow([Z["meta_group"][i], Z["meta_label"][i], Z["meta_k_true"][i], Z["meta_nsyn"][i],
                        Z["meta_rank"][i]] + [int(wordrows[c][i]) for c in cols])
    show = ["partition", "rep", "method", "C", "same_word", "largest", "keff_src", "keff_pw50", "keff_mono",
            "keff_poly", "auc_pw50_src", "auc_pw70_src", "auc_poly_mono", "rho_poly_gold", "rho_sample_nsyn",
            "rho_sample_rank", "pw50_both", "pw50_both_swap", "pw70_both", "pw70_both_swap", "nmi_lex"]
    print("\t".join(show))
    for r in summary:
        print("\t".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in show))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding")
    ap.add_argument("--load", help="saved .npz from a previous compute (skips the per-word step)")
    ap.add_argument("--gold", default="data/polysemous_494words_gold.tsv")
    ap.add_argument("--words", default="data/polysemous_300words.csv")
    ap.add_argument("--max-words", type=int, default=50000)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--pseudo", type=int, default=150, help="pseudo-words per alpha")
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--pcs", type=int, default=3, help="top PCs removed for the raw representation")
    ap.add_argument("--partitions", default="fix6,silh,rand6")
    ap.add_argument("--methods", default="agglo,kmeans")
    ap.add_argument("--dump-cut", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.partitions = args.partitions.split(","); args.methods = args.methods.split(",")
    if args.load:
        Z = dict(np.load(args.load, allow_pickle=False))
        words, M = (load_embedding(args.embedding, args.max_words) if args.embedding else (None, None))
    else:
        Z, words, M = compute(args)
    analyze(Z, words, M, args)


if __name__ == "__main__":
    main()
