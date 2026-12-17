# Competitive DQI bounded pair search

This targets the real public 33.6 DQI component with SHA-256
`3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f`, not
the 4b57 trace or our reference builder. Provide the KMB separately as a
Kaggle Dataset / attached competition notebook output; it is not in Git.
For the newer Seven Controls portfolio use `--profile seven-controls-33.63922`
to pin its different DQI hash `fc9140245ef7491f899466d4bae1c16a91b2321d2163c3579d52abebee0046b6`.
The portfolio ZIP `af3783faf2126b5467a2a5cee9fede3254100024d3573e285c30886a565f6378`
is available locally under `data/external/imports/public-33.63922-af3783fa`;
that data is ignored by Git. The author's reported leaderboard score is not
a verified submission result for this team.

`tools/dqi_frontier_pair_search.py` checks the hash, runs an official 102400
shot default baseline with batch 256 and one worker, converts KMB to KMX, and
looks for identical unconditional self-inverse gates separated only by gates
on disjoint qubits, within a bounded window. HMR, reset, classical operations,
conditional operations, tags and unknown instructions are barriers. It never
promotes a failed control; when nothing cancels, it reports `no_candidate`.
If a candidate exists, it screens 256 shots then runs full default, s1 and s2.
Compare score and errors as well as qubits and mean Toffolis. `--seed 7` and
`--log2-delta 0` apply only to the preliminary screen.

This is a deliberately narrow hypothesis, not a broad architecture optimizer;
it may produce no candidate and finish early. The six-hour budget bounds child
verifier time and stage launches, not the duration or memory use of KMB/KMX
conversion or a rewrite already underway. Large intermediate KMX and KMB files
require substantial disk and RAM; OOM or interrupted output is not a PASS.
Results and errors are written to `summary.json` and separate stdout/stderr.

From a Kaggle notebook after clone and attaching the input KMB:

```
python -u tools/dqi_frontier_pair_search.py --circuit /kaggle/input/CHANGE-ME/dqi.kmb --out /kaggle/working/dqi-frontier-pairs --hours 5.5 --window 64
```

Run the lightweight tests with `python tools/test_dqi_frontier_pair_search.py`.
`--allow-unpinned` exists only for toy tests; do not use it to label a circuit
as the 33.6 DQI component. Do not upload competition credentials to Kaggle.
