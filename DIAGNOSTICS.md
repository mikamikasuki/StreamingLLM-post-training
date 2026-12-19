# Table 4 and the language diagnostic

Use the README environment and the eight fresh plain-format checkpoints in TRAIN.md. The streaming model generates a target followed by a fixed symbol, while target-echo generates a second target. The two adapters share the same decoding procedure.

~~~bash
for size in 06 17; do
  model=base
  if [ "$size" = 17 ]; then model=explore13/q17; fi
  for seed in 714031 714037; do
    for kind in fixed proj; do
      name=s43_${size}_${seed}_plain${kind}
      python explore13/dev43.py --base "$model" --checkpoint "explore13/jobs/$name/step768" --kind "$kind" --output "out/$name"
    done
  done
done
python explore13/nl45.py --base explore13/q17 --output out/natural17
python explore13/nl45.py --base q4 --output out/natural4
~~~

Read table4.json per adapter. In the contrast panel, the paper's stale column is the 576 **expired** cases. The other 1,728 cases combine advice, notices and older revision numbers (called stale in the generator). The 896 decisions with the correct target supplied are scored on a separate grid and require both operation and argument. This intervention is diagnostic only.

For the base models use summary.json, keys en/3/arrival/last and zh/3/arrival/last. Each counts all 512 final-message instances, including repeated time pairs. Expiry includes equality. The English and Chinese answers are constrained to their respective two single-token choices.
