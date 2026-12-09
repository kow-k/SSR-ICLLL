#!/usr/bin/env python3
"""
fig_subsense_radial.py -- Fig.2-style radial dendrogram of subsense vectors from subsense_global.py.

Takes a saved run (sg_*.npz, partition fix6 = 6 groups per word), picks a readable subset of words,
and draws all their group centroids (raw representation: vocab mean + top PCs removed, as in the
global clustering) with sense_cluster_radial.py (average link, cosine).
Leaf label: word[nearest vocabulary word to the group centroid, the word itself excluded].
  word      gold polysemous word        word°   strictly monosemous control
  a+b       pseudo-word (alpha shown in the listing)   sources appear as monosemous controls
Legend: the n color clusters, named by the 3 vocabulary words nearest their mean.

Usage (repo root):
  python fig_subsense_radial.py --npz sg_200d.npz --embedding glove.6B.200d.txt --out fig_subsense_200d
Writes <out>.png, <out>.pdf and <out>_groups.tsv (every leaf: word, group, size, color cluster, 5 nearest words).
"""
import argparse
import csv

import numpy as np

from sense_cluster_radial import create_radial_dendrogram, hierarchical_cluster, cut_tree
from subsense_global import load_embedding, represent, unit_rows

DIAG_POLY = ["bank", "bat", "cell", "crane", "bass", "party", "plant", "mouse", "spring", "match",
             "pitch", "seal", "court", "bug", "chip"]
DIAG_MONO = ["museum", "sodium", "wife", "terrorist", "biography"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--out", default="fig_subsense_200d")
    ap.add_argument("--n-poly", type=int, default=45, help="polysemous words (diagnostic list + random gold)")
    ap.add_argument("--n-mono", type=int, default=15)
    ap.add_argument("--n-pseudo", type=int, default=4, help="pseudo-words per alpha (0.5, 0.7)")
    ap.add_argument("--n-clusters", type=int, default=10)
    ap.add_argument("--partition", default="fix6")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    Z = dict(np.load(args.npz))
    words, M = load_embedding(args.embedding, 50000)
    X0 = M - Z["vocab_mean"]; P = Z["vocab_pcs"]
    Mabtt = unit_rows(X0 - (X0 @ P.T) @ P)
    g, lbl = Z["meta_group"], Z["meta_label"]
    idx_of = {(g[i], lbl[i]): i for i in range(len(g))}
    # words in E_sub under any group (plant etc. may be in the frequency sample)
    any_of = {}
    for i in range(len(g)):
        any_of.setdefault(lbl[i], i)

    chosen = []
    for w in DIAG_POLY:
        if w in any_of:
            chosen.append(any_of[w])
    pool = [i for i in np.where(g == "poly")[0] if i not in chosen]
    chosen += list(rng.choice(pool, max(0, args.n_poly - len(chosen)), replace=False))
    mono = [any_of[w] for w in DIAG_MONO if w in any_of]
    mpool = [i for i in np.where(g == "mono")[0] if i not in mono]
    mono += list(rng.choice(mpool, max(0, args.n_mono - len(mono)), replace=False))
    chosen += mono
    srcpair = Z["srcpair"]
    for tag in ("pw50", "pw70"):
        for i in rng.choice(np.where(g == tag)[0], args.n_pseudo, replace=False):
            chosen.append(i)
            for s in srcpair[i].split("|"):
                chosen.append(idx_of[("src", s)])
    chosen = list(dict.fromkeys(int(i) for i in chosen))

    p = args.partition
    X = represent(Z, p, "raw")
    word = Z[f"{p}_word"]
    rows = np.where(np.isin(word, chosen))[0]
    V = X[rows]
    labels, info = [], []
    for r in rows:
        i = word[r]
        w = str(lbl[i])
        sims = M @ Z[f"{p}_cent"][r]
        excl = set(w.split("+"))
        nn = [words[j] for j in np.argsort(-sims)[:12] if words[j] not in excl][:5]
        mark = "°" if g[i] in ("mono", "src") else ""
        if g[i] in ("pw50", "pw70"):
            w = w + ("(.5)" if g[i] == "pw50" else "(.7)")
        labels.append(f"{w}{mark}[{nn[0]}]")
        info.append((w + mark, g[i], int(Z[f"{p}_grp"][r]), int(Z[f"{p}_size"][r]), " ".join(nn)))

    L = hierarchical_cluster(V, "average", "cosine")
    cid = cut_tree(L, args.n_clusters) - 1
    names = {}
    for c in sorted(set(cid)):
        d = V[cid == c].mean(0)
        top = [words[j] for j in np.argsort(-(Mabtt @ d))[:3]]
        names[c] = "/".join(top)
    n = len(labels)
    fig = create_radial_dendrogram(V, labels, cluster_labels=cid, cluster_names=names,
                                   linkage_method="average", figsize=(26, 26),
                                   title=f"{n} subsense vectors of {len(chosen)} words (GloVe 200d, k = 6 per word)",
                                   output_path=None, label_fontsize=6, branch_linewidth=0.6,
                                   label_margin=0.30, show_title=True)
    fig.savefig(args.out + ".png", dpi=150, bbox_inches="tight")
    fig.savefig(args.out + ".pdf", bbox_inches="tight")
    with open(args.out + "_groups.tsv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter="\t")
        wr.writerow(["word", "set", "group", "size", "color_cluster", "cluster_name", "nearest_words"])
        for (w, s, j, sz, nn), c in sorted(zip(info, cid), key=lambda t: (t[0][0], t[0][2])):
            wr.writerow([w, s, j, sz, int(c), names[c], nn])
    print(f"{n} leaves, {len(chosen)} words; clusters: " +
          "; ".join(f"{c}:{names[c]}({int((cid == c).sum())})" for c in sorted(names)))


if __name__ == "__main__":
    main()
