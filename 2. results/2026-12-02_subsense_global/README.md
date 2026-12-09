# 2026-12-02 — Global clustering of subsense vectors (sense counting)

Script: `subsense_global.py` (repo root); post-hoc mass-weighted readouts: `sg_mass.py`.
Embedding: GloVe 6B 200d, top 50k words. Pools K = 50. Seed 0 (main) and seed 1 (replication: new sample, new pseudo-word pairs).

```
python subsense_global.py --embedding glove.6B.200d.txt --out sg_200d
python subsense_global.py --embedding glove.6B.200d.txt --seed 1 --partitions fix6,rand6 --out sg_200d_seed1
python sg_mass.py sg_200d.npz      # needs the .npz, not kept here (74 MB; regenerate with the first line)
```

Design (fixed before results): per word, SSR spectral partition with k = 6 (fix6) or silhouette-chosen k in 2..7 (silh); null = fix6 labels permuted (rand6). Every group centroid of every word clustered together (average-link cosine, k-means; C = 50…1000 clusters), as raw centroids (vocab mean + top 3 PCs removed) or residuals (centroid − word's pool mean). Count = number of distinct global clusters a word's groups land in (k_eff). Words: 249 gold poly, 249 rank-matched strict-mono, 150 pseudo-words each at α = 0.5/0.7, their 600 sources, ~1,900 sampled words over log-frequency bands.

Files: `*_summary.csv` (one row per partition × representation × method × C), `*_words.csv` (k_eff per word), `*_clusters_fix6_*_C200.tsv` (global clusters: size, distinct words, nearest vocabulary words, members), `sg_200d_mass_posthoc.txt` (entropy-based and ≥20%-mass counts; added after seeing results).

See `claude/program-state.md` §5i in the Sense separation project for the reading.
