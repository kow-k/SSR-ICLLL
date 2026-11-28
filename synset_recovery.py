#!/usr/bin/env python3
"""
synset_recovery.py -- do SSR's sense vectors recover a word's WordNet synsets?
Synset recovery rate by R-precision, reported per hypernym level i, with a swap null.

For each word w (from --words) and each of its target synsets S:
  vocabulary B(S, i)  single-word lemmas of S, of its hyponyms (--hypo-depth levels), and of
                      its hypernyms up to i levels up (i = 0, 1, 2, ...); optionally the
                      co-hyponyms (other children of S's direct hypernyms, --cohyponyms).
                      Hypernyms that are too general (WordNet min_depth < --min-depth, e.g.
                      entity, object, whole) are skipped. Words are lemmatized, kept only if
                      in the embedding's working vocabulary (--max-words), and w itself is
                      removed. Words shared by two or more of w's target synsets are removed
                      (they cannot tell w's senses apart). A synset with |B| < --min-size is
                      unscorable.
  targets             the first --max-senses scorable synsets of w in WordNet frequency order
                      (by lemma count of w, across the parts of speech in --pos); a word needs
                      at least 2. Targets are fixed at level i = 0 so every level scores the
                      same synsets; larger i only enlarges B.
  sense vectors       fresh SSR: the K (--topk) nearest neighbors of w partitioned spectrally
                      into k = number of targets; centroids. (Or --senses JSON vectors.)
  R-precision         for vector u and synset S: k_S = min(|B|, --kmax); take the k_S nearest
                      distinct lemmas of u (w and its forms excluded); R = |hits| / k_S.
  matching            vectors <-> target synsets one-to-one (Hungarian on R).
  success             matched R >= threshold (each threshold in --thresholds is reported).
Recovery rate = successes / scorable target synsets.

Targets (--targets, --pos): by default each word gets as many target synsets as the word
list's expected_senses column, taken in WordNet frequency order among scorable synsets of
one part of speech (verbs for domain_primary = action, nouns otherwise). Multiword lemmas
(e.g. depository_financial_institution) are never used.

Monosemous ceiling (--mono): every polysemous target synset is matched to a strictly
monosemous word (exactly one synset in any part of speech, not a name, attested in SemCor) of
the same part of speech, nearest in frequency rank and in level-0 vocabulary size |B|, drawn
without replacement. The monosemous word's OWN vector (no SSR, nothing to separate) is scored
the same way against its synset: the best this instrument can show for a correctly separated
sense. Its swap null scores it against another monosemous word's synset. Reported:
  relative recovery = (real - swap) / (mono - mono_swap)   (0 = chance, 1 = as good as a
  word with a single sense), for mean R-precision and each recovery rate.

Gold targets (--gold FILE): the target synsets of each word are read from a curated mapping
(columns word, synset; synset NONE = the intended sense is not in WordNet). Mixed parts of
speech are allowed. Mapped senses with |B| < --min-size are reported as unscorable.

Lemma-level embedding (--lemma-avg): WordNet's units are lemmas, GloVe's are word forms.
  none   raw forms (neighbors are still lemmatized and de-duplicated when scored)
  mean   each lemma's vector = mean of the unit vectors of all its forms in the vocabulary
  freq   the same, weighted by frequency (GloVe rank order, weight ~ 1/rank)
  A form is assigned to its WordNet base form (noun, then verb, then adjective reading, as
  wn.morphy gives it); ambiguous forms such as "saw" go to the first reading only. With mean
  or freq, SSR itself runs on the lemma vectors, so the condition changes the sense vectors,
  not only the scoring; compare it with none.

Conditions (same vectors, same scoring):
  real    w's vectors against w's own target synsets
  swap    w's vectors against the target synsets of a partner word with the same number of
          targets and no synset in common, prepared the same way (partner's own word removed)
  random  centroids of a random partition of w's neighbors against w's own synsets
Reported per level i: mean R-precision and recovery rate at each threshold, real vs swap
(difference with a bootstrap 95% CI over words) and random.

Run from the repository root (needs sense_explorer/, io_utils.py, adaptive_k.py, NLTK wordnet):
  python synset_recovery.py --embedding glove.6B.100d.txt --words data/polysemous_300words.csv \
      --levels 0,1,2 --csv sr_100d.csv --show bank,cell,plant
"""
import argparse
import csv
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

from io_utils import Emb, _unit_rows
from adaptive_k import load_raw, cluster, CLUSTER_METHODS

POSMAP = {"n": "n", "v": "v", "a": "a", "r": "r"}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-10)


META = {}


def load_words(path):
    """Word list; also records expected_senses (max over a word's rows) and domain_primary."""
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            w = (r.get("word") or "").strip().lower()
            if w and not w.startswith("#"):
                w = w.split("_")[0]
                try:
                    e = int(float(r.get("expected_senses") or 0))
                except ValueError:
                    e = 0
                dom = (r.get("domain_primary") or "").strip().lower()
                if w not in out:
                    out.append(w); META[w] = dict(expected=e, domain=dom)
                else:
                    META[w]["expected"] = max(META[w]["expected"], e)
    return out


def pos_of(w, args):
    if args.pos == "auto":
        return ["v"] if META.get(w, {}).get("domain") == "action" else ["n"]
    return [POSMAP[p] for p in args.pos.split(",")]


def n_targets(w, args):
    if args.targets == "expected" and META.get(w, {}).get("expected", 0) >= 2:
        return META[w]["expected"]
    return args.max_senses


class Lemmatizer:
    def __init__(self, wn):
        self.wn, self.cache = wn, {}

    def __call__(self, x):
        if x not in self.cache:
            lem = x
            for p in ("n", "v", "a"):
                m = self.wn.morphy(x, p)
                if m:
                    lem = m
                    break
            self.cache[x] = lem
        return self.cache[x]


def lemma_words(s):
    return {l.name().lower() for l in s.lemmas() if "_" not in l.name() and "-" not in l.name()}


def raw_vocab(s, level, hypo_depth, cohypo, min_depth):
    words = set(lemma_words(s))
    frontier = [s]
    for _ in range(hypo_depth):
        frontier = [h for x in frontier for h in x.hyponyms()]
        for h in frontier:
            words |= lemma_words(h)
    up = [s]
    for _ in range(level):
        up = [h for x in up for h in x.hypernyms() if h.min_depth() >= min_depth]
        for h in up:
            words |= lemma_words(h)
    if cohypo:
        for h in s.hypernyms():
            if h.min_depth() >= min_depth:
                for c in h.hyponyms():
                    if c != s:
                        words |= lemma_words(c)
    return words


def candidate_synsets(w, wn, pos):
    ss = [s for p in pos for s in wn.synsets(w, pos=p)]
    def cnt(s):
        return sum(l.count() for l in s.lemmas() if l.name().lower() == w)
    return sorted(ss, key=lambda s: -cnt(s))


def prepare(w, wn, lemm, vocab_lem, args, level, targets=None):
    """Return {synset_name: set(B)} for w's targets at this level (targets fixed if given)."""
    cands = targets if targets is not None else candidate_synsets(w, wn, pos_of(w, args))
    sets = {}
    for s in cands:
        B = {lemm(x) for x in raw_vocab(s, level, args.hypo_depth, args.cohyponyms, args.min_depth)}
        sets[s.name()] = {x for x in B if x in vocab_lem and x != w}
    # remove words shared by two or more of w's candidate synsets
    from collections import Counter
    c = Counter(x for B in sets.values() for x in B)
    sets = {n: {x for x in B if c[x] == 1} for n, B in sets.items()}
    if targets is None:
        keep = [s for s in cands if len(sets[s.name()]) >= args.min_size][: n_targets(w, args)]
        return keep, {s.name(): sets[s.name()] for s in keep}
    out = {s.name(): sets[s.name()] for s in targets}
    if level > 0:
        # never let a higher level shrink a set: level-0 set plus the new, unshared words
        _, base = prepare(w, wn, lemm, vocab_lem, args, 0, targets)
        out = {n: base[n] | B for n, B in out.items()}
    return targets, out


def ranked_lemmas(emb, lemm, u, w, limit):
    sims = emb.M @ u
    order = np.argsort(-sims)[: limit * 6 + 50]
    out, seen = [], set()
    for j in order:
        x = lemm(emb.words[j])
        if x == w or x in seen:
            continue
        seen.add(x); out.append(x)
        if len(out) >= limit:
            break
    return out


def score(vecs, sets, emb, lemm, w, kmax):
    """Hungarian on R-precision; returns list of matched R per target synset."""
    names = list(sets)
    ranked = [ranked_lemmas(emb, lemm, u, w, kmax) for u in vecs]
    R = np.zeros((len(vecs), len(names)))
    for a, rl in enumerate(ranked):
        for b, n in enumerate(names):
            k = min(len(sets[n]), kmax)
            R[a, b] = len(set(rl[:k]) & sets[n]) / k
    ri, ci = linear_sum_assignment(-R)
    got = {names[c]: R[r, c] for r, c in zip(ri, ci)}
    return [got.get(n, 0.0) for n in names], ranked


def strict_mono_any(x, wn):
    S = wn.synsets(x)
    if len(S) != 1:
        return None
    s = S[0]
    if s.pos() not in ("n", "v") or wn.morphy(x, s.pos()) != x or s.instance_hypernyms():
        return None
    if sum(l.count() for l in s.lemmas() if l.name().lower() == x) < 1:
        return None
    return s


def boot(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--words", default="data/polysemous_300words.csv")
    ap.add_argument("--senses", default=None, help="optional sense-vector JSON instead of fresh SSR")
    ap.add_argument("--max-words", type=int, default=60000)
    ap.add_argument("--topk", type=int, default=50, help="K neighbors partitioned by SSR")
    ap.add_argument("--pos", default="auto",
                    help="auto: verbs for words whose domain_primary is 'action', nouns otherwise; or n / v / n,v")
    ap.add_argument("--targets", choices=["expected", "max"], default="expected",
                    help="expected: as many target synsets as the list's expected_senses; max: up to --max-senses")
    ap.add_argument("--levels", default="0,1,2")
    ap.add_argument("--hypo-depth", type=int, default=2)
    ap.add_argument("--cohyponyms", action="store_true")
    ap.add_argument("--min-depth", type=int, default=4, help="skip hypernyms more general than this")
    ap.add_argument("--min-size", type=int, default=3)
    ap.add_argument("--kmax", type=int, default=50)
    ap.add_argument("--max-senses", type=int, default=4)
    ap.add_argument("--thresholds", default="0.1,0.2,0.3")
    ap.add_argument("--lemma-avg", choices=["none", "mean", "freq"], default="none")
    ap.add_argument("--mono", action="store_true", help="add the monosemous-word ceiling")
    ap.add_argument("--gold", default=None, help="gold sense mapping, .csv or .tsv (columns word,synset; NONE = not in WordNet; k = max(rows, expected_senses))")
    ap.add_argument("--verbose", action="store_true", help="list unscorable gold senses")
    ap.add_argument("--cluster", choices=CLUSTER_METHODS, default="spectral",
                    help="partition of the neighbor pool (only this step changes)")
    ap.add_argument("--force-k", type=int, default=0, help="diagnostic: partition every word into this many groups")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", default="")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    levels = [int(x) for x in args.levels.split(",")]
    ths = [float(x) for x in args.thresholds.split(",")]

    from nltk.corpus import wordnet as wn
    try:
        wn.synsets("dog")
    except LookupError:
        import nltk; nltk.download("wordnet", quiet=True)
    rng = np.random.default_rng(seed := args.seed)
    np.random.seed(seed)
    words, Rm = load_raw(args.embedding, args.max_words)
    lemm = Lemmatizer(wn)
    if args.lemma_avg != "none":
        U = _unit_rows(Rm)
        groups, order = {}, []
        for r, x in enumerate(words):
            L = lemm(x)
            if L not in groups:
                groups[L] = []; order.append(L)
            groups[L].append(r)
        Lm = np.zeros((len(order), U.shape[1]))
        for i, L in enumerate(order):
            idx = np.array(groups[L])
            wt = 1.0 / (idx + 10.0) if args.lemma_avg == "freq" else np.ones(len(idx))
            Lm[i] = (wt[:, None] * U[idx]).sum(0) / wt.sum()
        merged = sum(len(v) > 1 for v in groups.values())
        print(f"lemma-level embedding ({args.lemma_avg}): {len(words)} forms -> {len(order)} lemmas; "
              f"{merged} lemmas merged from 2+ forms")
        words, Rm = order, Lm
        lemm.cache = {x: x for x in words}       # vocabulary entries are now lemmas
    emb = Emb(words, _unit_rows(Rm))
    vocab_lem = {lemm(x) for x in words}
    S = None
    if args.senses:
        import json
        S = {}
        for key, sv in json.load(open(args.senses)).items():
            b = key.split("_")[0]
            if b not in S:
                S[b] = [unit(np.asarray(v, float)) for kk, v in sv.items() if kk != "default"]

    W = [w for w in load_words(args.words) if w in emb.index]
    # targets fixed at level 0
    info, short, dropped, nsense = {}, 0, 0, {}
    if args.gold:
        gold, nnone = {}, 0
        with open(args.gold, encoding="utf-8", newline="") as f:
            delim = "\t" if args.gold.lower().endswith((".tsv", ".txt")) else ","
            for r in csv.DictReader(f, delimiter=delim):
                wd = r["word"].strip().lower()
                nsense[wd] = nsense.get(wd, 0) + 1
                g = (r.get("synset") or "").strip()
                if not g or g.upper() == "NONE":
                    nnone += 1; continue
                gold.setdefault(wd, []).append(wn.synset(g))
        # k = max(gold rows, the list's expected_senses): a gold file may list only the senses
        # that WordNet covers (NONE rows removed), so the row count alone can undercount the senses.
        for wd in nsense:
            nsense[wd] = max(nsense[wd], META.get(wd, {}).get("expected", 0))
        Lmax = max(levels)
        uns = []
        for w in W:
            if w not in gold or nsense.get(w, 0) < 2:
                dropped += 1; continue
            _, setsL = prepare(w, wn, lemm, vocab_lem, args, Lmax, gold[w])
            tg = [s for s in gold[w] if len(setsL[s.name()]) >= args.min_size]
            uns += [f"{w}:{s.name()}" for s in gold[w] if s not in tg]
            if tg:
                info[w] = gold[w]          # all mapped senses; filtered per level below
            else:
                dropped += 1
        print(f"gold targets from {args.gold}: {sum(len(v) for v in gold.values())} mapped senses, {nnone} not in "
              f"WordNet; {len(uns)} mapped senses unscorable even at level {Lmax} (|B| < {args.min_size}); "
              f"{dropped} words without any scorable sense. SSR k = max(gold senses incl. NONE rows, expected_senses); "
              f"each level scores the senses scorable at that level.")
        if uns and args.verbose:
            print("  unscorable: " + ", ".join(uns))
    else:
        for w in W:
            tg, _ = prepare(w, wn, lemm, vocab_lem, args, 0)
            short += len(tg) < n_targets(w, args)
            if len(tg) >= 2:
                info[w] = tg
            else:
                dropped += 1
        print(f"target synsets: {args.targets}, pos {args.pos}; {short} words have fewer scorable synsets than "
              f"requested; {dropped} words dropped (fewer than 2 scorable)")
    W = list(info)
    print(f"loaded {len(words)} words x {Rm.shape[1]}d; {len(W)} list words with scorable target synsets "
          f"(targets per word: mean {np.mean([len(info[w]) for w in W]):.2f})")

    # sense vectors
    vecs, rvecs = {}, {}
    for w in W:
        k = nsense[w] if args.gold else len(info[w])
        if args.force_k:
            k = args.force_k           # diagnostic: the same k for every word (k sweep)
        nb = emb.neighbors(w, args.topk)
        V = np.array([emb.M[emb.index[x]] for x in nb])
        if S is not None and w in S and len(S[w]) >= 1:
            vecs[w] = S[w]
        else:
            lab = cluster(V, k, args.cluster)
            vecs[w] = [unit(V[lab == i].mean(0)) for i in range(k) if np.any(lab == i)]
        rl = rng.integers(0, k, len(nb))
        rvecs[w] = [unit(V[rl == i].mean(0)) for i in range(k) if np.any(rl == i)]

    def partners(sets):
        """swap partner per word: same number of (scored) targets, no synset in common"""
        P, Wl = {}, list(sets)
        for w in Wl:
            names = set(sets[w])
            cand = [y for y in Wl if y != w and len(sets[y]) == len(sets[w]) and not (names & set(sets[y]))]
            P[w] = cand[rng.integers(len(cand))] if cand else None
        return P
    show = [x for x in args.show.split(",") if x]

    mono = []          # one (mono word, its synset) per polysemous target, matched
    if args.mono:
        Wset = set(W)
        pool = []
        for r, x in enumerate(emb.words):
            if not (x.isalpha() and x.islower() and len(x) >= 3) or x in Wset:
                continue
            s1 = strict_mono_any(x, wn)
            if s1 is None:
                continue
            B = {lemm(z) for z in raw_vocab(s1, 0, args.hypo_depth, args.cohyponyms, args.min_depth)}
            B = {z for z in B if z in vocab_lem and z != x}
            if len(B) >= args.min_size:
                pool.append(dict(word=x, syn=s1, rank=r, size=len(B), pos=s1.pos()))
        Lm_ = max(levels) if args.gold else 0
        sets0 = {w: prepare(w, wn, lemm, vocab_lem, args, Lm_, info[w])[1] for w in W}
        used = set()
        for w in W:
            for s in info[w]:
                tgt_r, tgt_n = emb.index[w], len(sets0[w][s.name()])
                if tgt_n < args.min_size:
                    continue
                cand = [m for m in pool if m["pos"] == s.pos() and m["word"] not in used]
                if not cand:
                    continue
                cost = [abs(np.log1p(m["rank"]) - np.log1p(tgt_r)) + abs(np.log(m["size"]) - np.log(tgt_n)) for m in cand]
                m = cand[int(np.argmin(cost))]
                used.add(m["word"]); mono.append(m)
        for i, m in enumerate(mono):            # mono swap partner: another matched mono word, same POS
            c = [j for j, o in enumerate(mono) if j != i and o["pos"] == m["pos"]]
            m["partner"] = mono[c[rng.integers(len(c))]] if c else None
        print(f"monosemous ceiling: {len(pool)} scorable strictly monosemous words; {len(mono)} matched "
              f"(median rank {np.median([m['rank'] for m in mono]):.0f} vs list {np.median([emb.index[w] for w in W]):.0f})")

    def mono_sets(m, lv):
        B = {lemm(z) for z in raw_vocab(m["syn"], lv, args.hypo_depth, args.cohyponyms, args.min_depth)}
        return {z for z in B if z in vocab_lem and z != m["word"]}

    def mono_R(m, B):
        k = min(len(B), args.kmax)
        rl = ranked_lemmas(emb, lemm, emb.M[emb.index[m["word"]]], m["word"], k)
        return len(set(rl[:k]) & B) / k if k else 0.0

    rows = []
    for lv in levels:
        sets = {w: prepare(w, wn, lemm, vocab_lem, args, lv, info[w])[1] for w in W}
        if args.gold:            # score only the senses scorable at this level
            sets = {w: {n: B for n, B in S_.items() if len(B) >= args.min_size} for w, S_ in sets.items()}
            sets = {w: S_ for w, S_ in sets.items() if S_}
        partner = partners(sets)
        per = {c: {} for c in ("real", "swap", "random")}
        for w in sets:
            per["real"][w], ranked = score(vecs[w], sets[w], emb, lemm, w, args.kmax)
            per["random"][w], _ = score(rvecs[w], sets[w], emb, lemm, w, args.kmax)
            y = partner[w]
            per["swap"][w] = score(vecs[w], sets[y], emb, lemm, w, args.kmax)[0] if y else None
            if lv == levels[0] and w in show:
                print(f"\n  {w}: targets " + ", ".join(f"{n} (|B|={len(B)})" for n, B in sets[w].items()))
                for a, rl in enumerate(ranked):
                    print(f"    vector {a}: {', '.join(rl[:10])}")
                print(f"    matched R-precision: " + ", ".join(f"{r:.2f}" for r in per['real'][w]))
        Ws = [w for w in sets if per["swap"][w] is not None]
        print(f"\n[level i={lv}]  {len(Ws)} words, {sum(len(sets[w]) for w in Ws)} target synsets; "
              f"mean |B| {np.mean([len(B) for w in Ws for B in sets[w].values()]):.1f}")
        mean_R = {c: np.array([np.mean(per[c][w]) for w in Ws]) for c in per}
        lo, hi = boot(mean_R["real"] - mean_R["swap"])
        print(f"  mean R-precision   real {mean_R['real'].mean():.3f}   swap {mean_R['swap'].mean():.3f}   "
              f"random {mean_R['random'].mean():.3f}   real-swap {mean_R['real'].mean()-mean_R['swap'].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        for t in ths:
            rate = {c: np.array([np.mean(np.array(per[c][w]) >= t) for w in Ws]) for c in per}
            lo, hi = boot(rate["real"] - rate["swap"])
            print(f"  recovery rate R>={t:.2f}   real {rate['real'].mean():.3f}   swap {rate['swap'].mean():.3f}   "
                  f"random {rate['random'].mean():.3f}   real-swap {rate['real'].mean()-rate['swap'].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        if mono:
            ml = [m for m in mono if len(mono_sets(m, lv)) >= args.min_size]
            mR = np.array([mono_R(m, mono_sets(m, lv)) for m in ml])
            mS = np.array([mono_R(m, mono_sets(m["partner"], lv)) if m["partner"] else np.nan for m in ml])
            ok = ~np.isnan(mS)
            mR, mS = mR[ok], mS[ok]
            den = mR.mean() - mS.mean()
            rel = (mean_R["real"].mean() - mean_R["swap"].mean()) / den if den > 0 else np.nan
            print(f"  monosemous ceiling ({ok.sum()} words): mean R-precision {mR.mean():.3f}   swap {mS.mean():.3f}   "
                  f"-> relative recovery {rel:.2f}")
            for t in ths:
                rm, rs = np.mean(mR >= t), np.mean(mS >= t)
                rate = {c: np.array([np.mean(np.array(per[c][w]) >= t) for w in Ws]) for c in ("real", "swap")}
                d2 = rm - rs
                rel = (rate["real"].mean() - rate["swap"].mean()) / d2 if d2 > 0 else np.nan
                print(f"    rate R>={t:.2f}   mono {rm:.3f}   mono swap {rs:.3f}   -> relative recovery {rel:.2f}")
        for w in Ws:
            for j, n in enumerate(sets[w]):
                rows.append(dict(level=lv, word=w, synset=n, size=len(sets[w][n]),
                                 R_real=per["real"][w][j], R_random=per["random"][w][j],
                                 partner=partner[w], R_swap=per["swap"][w][j]))
    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
