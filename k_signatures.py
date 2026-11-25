#!/usr/bin/env python3
"""
k_signatures.py -- can a word's neighbor pool tell how many senses it has?

Two questions, one pass over the pools:
  (1) k inference: does an internal criterion, swept over k = 1..KMAX, recover the number of
      senses? Calibrated first on pools whose answer is known (pseudo-words), then compared
      with the gold count on real polysemous words.
  (2) curve signatures: treat each pool's whole "scree" curve as a vector. Does it carry
      sense-count information (cross-validated classifier), and how do words cluster by it?

Pools (K nearest neighbors of a vector, K = --topk, the source words themselves excluded):
  poly    the gold-standard polysemous words; k_gold = max(gold rows, expected_senses)
  mono    strictly monosemous nouns, each matched 1:1 to a poly word by frequency rank
  pw2     two-sense pseudo-words, p = a*u1 + (1-a)*u2, a = 0.5 and 0.7 (unrelated monosemous nouns)
  pw3     three-sense pseudo-words, equal weights
  (the k = 1 calibration set is the monosemous sources of the pseudo-words, group "src")

Curves per pool (m = KMAX_CURVE points each), all null-referenced. The null pool permutes every
dimension independently across the pool (keeps each dimension's spread, removes group structure):
  sse     k-means within-cluster sum of squares for k = 1..m:  log W_k(null) - log W_k(pool)
          (Tibshirani's gap; > 0 where the pool clusters better than its null)
  lap     eigenvalues of SSR's normalized Laplacian:  lambda_i(null) - lambda_i(pool)
  pca     PCA explained-variance ratios of the pool minus those of the null
Criteria for k in 1..KMAX:
  gap      Tibshirani's rule: smallest k with Gap(k) >= Gap(k+1) - s(k+1)
  eigengap largest gap among the first KMAX+1 Laplacian eigenvalues, k = 1 allowed
  egnull   eigengap of the null-referenced spectrum (largest jump in lambda_null - lambda)
  silh     best silhouette over k = 2..KMAX (cannot return 1; reported for k >= 2 sets only)

Usage (repository root):
  python k_signatures.py --embedding glove.6B.100d.txt --csv ksig_100d.csv --npz ksig_100d.npz
  python k_signatures.py --analyze ksig_100d.npz [--analyze ksig_300d.npz ...]
  (split runs: --part 0/4 ... --part 3/4, then --analyze a.npz,b.npz,c.npz,d.npz)
The first call computes curves and criteria (several minutes); --analyze prints the calibration,
the oracle comparison, the classifier test and the curve clustering from the saved file.
"""
import argparse
import csv
import sys

import numpy as np

from io_utils import Emb, _unit_rows
from adaptive_k import load_raw, kmeans_best, unit, spectrum
from mono_vs_poly_k import strict_mono

KMAX = 6
KMAX_CURVE = 10


# ------------------------------------------------------------------ pools
def pool_of(emb, p, K, exclude):
    sims = emb.M @ p
    for w in exclude:
        if w in emb.index:
            sims[emb.index[w]] = -np.inf
    idx = np.argpartition(-sims, K)[:K]
    return emb.M[idx[np.argsort(-sims[idx])]]


def null_pool(V, rng):
    P = V.copy()
    for d in range(P.shape[1]):
        P[:, d] = P[rng.permutation(len(P)), d]
    return P


# ------------------------------------------------------------------ curves and criteria
def log_w(V, kmax, n_init):
    U = unit(V)
    out = [np.log(((U - U.mean(0)) ** 2).sum())]
    for k in range(2, kmax + 1):
        out.append(np.log(kmeans_best(U, k, n_init=n_init)[1] + 1e-12))
    return np.array(out)


def lap_vals(V, m):
    return spectrum(V, m + 1)[0][: m + 1]


def pca_ratio(V, m):
    X = unit(V); X = X - X.mean(0)
    s = np.linalg.svd(X, compute_uv=False) ** 2
    r = s / s.sum()
    return np.pad(r[:m], (0, max(0, m - len(r))))


def silhouette_best(V, kmax, n_init):
    U = unit(V)
    D = 1 - U @ U.T
    best, bk = -np.inf, 2
    for k in range(2, kmax + 1):
        lab = kmeans_best(U, k, n_init=n_init)[0]
        s = []
        for i in range(len(U)):
            same = lab == lab[i]
            a = D[i, same].sum() / max(same.sum() - 1, 1)
            b = min((D[i, lab == j].mean() for j in set(lab) if j != lab[i]), default=0)
            s.append((b - a) / max(a, b, 1e-12))
        if np.mean(s) > best:
            best, bk = np.mean(s), k
    return bk


def signatures(V, rng, B, n_init):
    m = KMAX_CURVE
    lw = log_w(V, m, n_init)
    lwn = np.array([log_w(null_pool(V, rng), m, n_init) for _ in range(B)])
    gap = lwn.mean(0) - lw
    sk = lwn.std(0) * np.sqrt(1 + 1 / B)
    lam = lap_vals(V, m)
    lamn = np.mean([lap_vals(null_pool(V, rng), m) for _ in range(B)], axis=0)
    pr = pca_ratio(V, m)
    prn = np.mean([pca_ratio(null_pool(V, rng), m) for _ in range(B)], axis=0)
    # criteria
    k_gap = KMAX
    for k in range(1, KMAX):
        if gap[k - 1] >= gap[k] - sk[k]:
            k_gap = k
            break
    g = np.diff(lam[: KMAX + 1])                      # gaps after lambda_1..lambda_KMAX
    k_eig = int(np.argmax(g)) + 1
    dn = (lamn - lam)[: KMAX + 1]                     # how much lower than null each eigenvalue is
    k_egn = int(np.argmax(-np.diff(dn))) + 1          # largest drop in the null-referenced spectrum
    return dict(sse=gap, lap=(lamn - lam)[1: m + 1], pca=pr - prn,
                raw_sse=lw - lw[0], raw_lap=lam[1: m + 1], raw_pca=pr,
                k_gap=k_gap, k_eig=k_eig, k_egn=k_egn, k_silh=silhouette_best(V, KMAX, n_init))


# ------------------------------------------------------------------ word sets
def load_gold(path_gold, path_words):
    exp = {}
    with open(path_words, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            w = r["word"].strip().lower()
            try:
                e = int(float(r.get("expected_senses") or 0))
            except ValueError:
                e = 0
            exp[w] = max(exp.get(w, 0), e)
            exp.setdefault(("dom", w), r.get("domain_primary", ""))
    rows, pos = {}, {}
    delim = "\t" if path_gold.lower().endswith((".tsv", ".txt")) else ","
    with open(path_gold, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter=delim):
            w = r["word"].strip().lower()
            rows[w] = rows.get(w, 0) + 1
            s = (r.get("synset") or "").strip()
            if s and s.upper() != "NONE":
                pos.setdefault(w, []).append(s.split(".")[-2])
    out = {}
    for w, n in rows.items():
        P = pos.get(w, ["n"])
        out[w] = dict(k=max(n, exp.get(w, 0)), pos="n" if P.count("n") >= len(P) / 2 else "v/a",
                      domain=exp.get(("dom", w), ""))
    return out


def mono_candidates(emb, wn, lo, hi, exclude):
    lem = set(wn.all_lemma_names())
    return [i for i in range(lo, min(hi, len(emb.words)))
            if (w := emb.words[i]).isalpha() and w.islower() and len(w) >= 3
            and w in lem and w not in exclude and strict_mono(w, wn)]


def unrelated(emb, idx, rng, n, max_cos=0.15, tries=200):
    for _ in range(tries):
        c = list(rng.choice(idx, n, replace=False))
        M = emb.M[c]
        G = M @ M.T
        if np.all(G[np.triu_indices(n, 1)] <= max_cos):
            return [emb.words[i] for i in c]
    return None


# ------------------------------------------------------------------ compute
def compute(args):
    from nltk.corpus import wordnet as wn
    try:
        wn.synsets("dog")
    except LookupError:
        import nltk; nltk.download("wordnet", quiet=True)
    words, R = load_raw(args.embedding, args.max_words)
    emb = Emb(words, _unit_rows(R))
    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)
    gold = load_gold(args.gold, args.words)
    poly = [w for w in gold if w in emb.index and gold[w]["k"] >= 2]
    cand = mono_candidates(emb, wn, 100, 60000, set(gold))
    # frequency-matched monosemous controls
    free = sorted(cand)
    mono = []
    for w in sorted(poly, key=lambda x: emb.index[x]):
        if not free:
            break
        j = min(range(len(free)), key=lambda t: abs(free[t] - emb.index[w]))
        mono.append(emb.words[free.pop(j)])
    src_idx = [i for i in cand if 1000 <= i <= 30000]
    print(f"loaded {len(words)} x {R.shape[1]}d; {len(poly)} poly, {len(mono)} frequency-matched mono, "
          f"{len(src_idx)} pseudo-word source candidates")

    items = []                                  # (group, label, k_true, vector, exclude, meta)
    for w in poly:
        items.append(("poly", w, gold[w]["k"], emb.M[emb.index[w]], (w,), gold[w]))
    for w in mono:
        items.append(("mono", w, 1, emb.M[emb.index[w]], (w,), {}))
    for _ in range(args.pseudo):
        s = unrelated(emb, src_idx, rng, 1)
        items.append(("src", s[0], 1, emb.M[emb.index[s[0]]], tuple(s), {}))
    for a in (0.5, 0.7):
        for _ in range(args.pseudo):
            s = unrelated(emb, src_idx, rng, 2)
            if s is None:
                continue
            u = [emb.M[emb.index[x]] for x in s]
            items.append((f"pw2_{a}", "+".join(s), 2, unit((a * u[0] + (1 - a) * u[1])[None])[0], tuple(s), {}))
    for _ in range(args.pseudo):
        s = unrelated(emb, src_idx, rng, 3)
        if s is None:
            continue
        u = [emb.M[emb.index[x]] for x in s]
        items.append(("pw3", "+".join(s), 3, unit((sum(u) / 3)[None])[0], tuple(s), {}))

    if args.part:
        i, n_parts = (int(t) for t in args.part.split("/"))
        items = items[i::n_parts]
        print(f"part {i}/{n_parts}: {len(items)} pools")
    recs, curves = [], {c: [] for c in ("sse", "lap", "pca", "raw_sse", "raw_lap", "raw_pca")}
    for n, (g, lab, k, vec, exc, meta) in enumerate(items, 1):
        V = pool_of(emb, vec, args.topk, exc)
        sig = signatures(V, rng, args.nulls, args.n_init)
        first = exc[0]
        recs.append(dict(group=g, item=lab, k_true=k, rank=emb.index.get(first, -1),
                         pos=meta.get("pos", "n"), domain=meta.get("domain", ""),
                         k_gap=sig["k_gap"], k_eig=sig["k_eig"], k_egn=sig["k_egn"], k_silh=sig["k_silh"]))
        for c in curves:
            curves[c].append(sig[c])
        if n % 100 == 0:
            print(f"  {n}/{len(items)} pools", flush=True)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
            w.writeheader(); w.writerows(recs)
        print(f"wrote {args.csv}")
    if args.npz:
        np.savez(args.npz, dim=R.shape[1], topk=args.topk,
                 **{f"meta_{c}": np.array([r[c] for r in recs]) for c in recs[0]},
                 **{f"curve_{c}": np.array(v) for c, v in curves.items()})
        print(f"wrote {args.npz}")


# ------------------------------------------------------------------ analyze
def load_parts(path):
    """path: one .npz, or several comma-separated parts of the same run (--part)."""
    parts = [np.load(p, allow_pickle=True) for p in path.split(",")]
    Z = {k: (np.concatenate([q[k] for q in parts]) if k.startswith(("meta_", "curve_")) else parts[0][k])
         for k in parts[0].files}
    return Z


def analyze(path, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import roc_auc_score
    from scipy.cluster.hierarchy import linkage, fcluster
    Z = load_parts(path)
    meta = {k[5:]: Z[k] for k in Z if k.startswith("meta_")}
    C = {k[6:]: Z[k] for k in Z if k.startswith("curve_")}
    g, kt = meta["group"], meta["k_true"].astype(int)
    print(f"\n==================== {path}: {int(Z['dim'])}d, K = {int(Z['topk'])}")

    print("\n[1] k criteria on pools with a known answer: share of pools given each k̂ (k̂ = 1 .. 6+)")
    order = ["src", "mono", "pw2_0.5", "pw2_0.7", "pw3"]
    for crit in ("k_gap", "k_eig", "k_egn", "k_silh"):
        print(f"  {crit}")
        for grp in order:
            m = g == grp
            if not m.any():
                continue
            kh = meta[crit][m].astype(int)
            dist = " ".join(f"{np.mean(np.minimum(kh, 6) == j):.2f}" for j in range(1, 7))
            acc = np.mean(kh == kt[m][0])
            print(f"    {grp:8s} (k={kt[m][0]}, n={m.sum():3d})  {dist}   correct {acc:.2f}")

    print("\n[2] real words: k̂ vs gold k (poly) and false 'polysemous' on matched mono")
    for crit in ("k_gap", "k_eig", "k_egn", "k_silh"):
        p, mo = g == "poly", g == "mono"
        kh, kg = meta[crit][p].astype(int), kt[p]
        exact = np.mean(kh == kg)
        print(f"  {crit:7s} poly: exact {exact:.2f}, k̂>=2 {np.mean(kh >= 2):.2f}, k̂<gold {np.mean(kh < kg):.2f}, "
              f"k̂>gold {np.mean(kh > kg):.2f}  |  mono k̂>=2 {np.mean(meta[crit][mo].astype(int) >= 2):.2f}")
    kg = kt[g == "poly"]
    print(f"  gold k distribution (poly): " + ", ".join(f"k={j}: {np.sum(kg == j)}" for j in sorted(set(kg))))

    print("\n[3] curve signatures: cross-validated logistic regression (5 folds)")
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    def auc_of(X, y):
        pr = cross_val_predict(lr(), X, y, cv=cv, method="predict_proba")[:, 1]
        return roc_auc_score(y, pr)
    tasks = [("mono vs poly", (g == "mono") | (g == "poly"), lambda s: (g[s] == "poly").astype(int)),
             ("mono vs poly (noun poly only)", (g == "mono") | ((g == "poly") & (meta["pos"] == "n")),
              lambda s: (g[s] == "poly").astype(int)),
             ("src vs pw2 a=0.5", (g == "src") | (g == "pw2_0.5"), lambda s: (g[s] != "src").astype(int)),
             ("src vs pw2 a=0.7", (g == "src") | (g == "pw2_0.7"), lambda s: (g[s] != "src").astype(int))]
    feats = {"sse": C["sse"], "lap": C["lap"], "pca": C["pca"],
             "all three": np.hstack([C["sse"], C["lap"], C["pca"]]),
             "raw curves (no null)": np.hstack([C["raw_sse"], C["raw_lap"], C["raw_pca"]])}
    rank = meta["rank"].astype(float)
    lrk = np.log1p(rank)[:, None]
    for name, sel, yf in tasks:
        y = yf(sel)
        line = f"  {name:30s}"
        for fn, X in feats.items():
            line += f"  {fn} {auc_of(X[sel], y):.2f}"
        line += f"  | log-rank only {auc_of(lrk[sel], y):.2f}"
        print(line)
    # frequency control for real words: monosemous words are rarer than the list words, so
    # (a) add log rank to the model and compare with log rank alone, and
    # (b) refit on a subset balanced within 10 log-rank bins
    sel = (g == "mono") | (g == "poly")
    y = (g[sel] == "poly").astype(int)
    Xall = np.hstack([C["sse"], C["lap"], C["pca"]])
    print(f"  median frequency rank: poly {np.median(rank[g == 'poly']):.0f}, mono {np.median(rank[g == 'mono']):.0f}")
    print(f"  mono vs poly, curves + log-rank {auc_of(np.hstack([Xall[sel], lrk[sel]]), y):.2f}  vs log-rank alone "
          f"{auc_of(lrk[sel], y):.2f}")
    rs = np.random.default_rng(seed)
    idx = np.where(sel)[0]
    bins = np.quantile(lrk[idx, 0], np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(bins, lrk[idx, 0], side="right") - 1, 0, 9)
    keep = []
    for j in range(10):
        P = idx[(b == j) & (g[idx] == "poly")]; M = idx[(b == j) & (g[idx] == "mono")]
        n = min(len(P), len(M))
        keep += list(rs.choice(P, n, replace=False)) + list(rs.choice(M, n, replace=False))
    keep = np.array(sorted(keep))
    yb = (g[keep] == "poly").astype(int)
    print(f"  rank-balanced subset (n = {len(keep)}): curves {auc_of(Xall[keep], yb):.2f}, "
          f"log-rank {auc_of(lrk[keep], yb):.2f}")

    print("\n[4] clustering the curves of real words (poly + mono), Ward, 4 clusters")
    sel = (g == "poly") | (g == "mono")
    X = StandardScaler().fit_transform(np.hstack([C["sse"], C["lap"], C["pca"]])[sel])
    U, S, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    pc = U * S
    ev = S ** 2 / (S ** 2).sum()
    lr_ = np.log1p(rank[sel])
    print(f"  PCA of curves: PC1 {ev[0]:.2f}, PC2 {ev[1]:.2f} of variance; "
          f"corr(PC1, log rank) {np.corrcoef(pc[:, 0], lr_)[0, 1]:+.2f}, corr(PC2, log rank) {np.corrcoef(pc[:, 1], lr_)[0, 1]:+.2f}; "
          f"corr(PC1, poly) {np.corrcoef(pc[:, 0], (g[sel] == 'poly'))[0, 1]:+.2f}")
    cl = fcluster(linkage(X, "ward"), 4, "maxclust")
    gs, ks, ps = g[sel], kt[sel], meta["pos"][sel]
    print(f"  {'cluster':>7s} {'n':>4s} {'poly share':>10s} {'mean gold k':>11s} {'verb/adj':>8s} {'median rank':>11s}")
    for c in sorted(set(cl)):
        m = cl == c
        mk = ks[m & (gs == "poly")]
        print(f"  {c:7d} {m.sum():4d} {np.mean(gs[m] == 'poly'):10.2f} {mk.mean() if len(mk) else float('nan'):11.2f} "
              f"{np.mean(ps[m] != 'n'):8.2f} {np.median(rank[sel][m]):11.0f}")
    print(f"  overall poly share {np.mean(gs == 'poly'):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding")
    ap.add_argument("--gold", default="data/polysemous_494words_gold.tsv")
    ap.add_argument("--words", default="data/polysemous_300words.csv")
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--max-words", type=int, default=60000)
    ap.add_argument("--pseudo", type=int, default=150, help="pools per pseudo-word group")
    ap.add_argument("--nulls", type=int, default=5, help="null pools per pool (gap statistic)")
    ap.add_argument("--n-init", type=int, default=3, help="k-means restarts inside the curves")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", default=None, help="i/N: compute only every N-th pool from i (for split runs)")
    ap.add_argument("--csv")
    ap.add_argument("--npz")
    ap.add_argument("--analyze", action="append", default=[], help="saved .npz to analyze (repeatable)")
    args = ap.parse_args()
    if args.analyze:
        for p in args.analyze:
            analyze(p, args.seed)
        return 0
    if not args.embedding:
        ap.error("--embedding is required unless --analyze is given")
    compute(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
