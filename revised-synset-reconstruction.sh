cd ~/Dropbox/GitHub/SSR-ICLLL
E=~/Dropbox/Embeddings/Sense-separation

for m in none freq; do
  python synset_recovery.py --embedding $E/glove.6B.100d.txt \
    --words data/polysemous_300words.csv \
    --levels 0,1,2 --lemma-avg $m --csv sr_100d_$m.csv --show bank,cell,plant,spring
done