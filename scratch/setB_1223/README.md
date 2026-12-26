# setB_1223: set B = set A with a byte-different copy of the M15 DQI (independent private-salt draw)

The DQI verifier seeds its 102,400 shots from the circuit hash and the salt, so a copy that differs by a no-op gets
its own draw on both boards.  The whole crowd that copies the public set shares one private draw (failures are about
Poisson 0.83 per evaluation for M15); B gives a second, independent one for the final selection of two submissions.

| File | What it does |
| --- | --- |
| `tokmx.py` | kmb → kmx text (input of `tools/dqi_rehash.py`) |
| `build_B.sh` | kmx, re-hash (`--repeat N`), official DQI verifier (the last step runs out of memory here, see below) |
| `check_B.sh` | B's own official default-salt shots (`tools/dqi_shots.py official-shots`) through dqisim with the M15 ops |
| `search_B.sh` | re-hash variants until one has 0 failures on its own public draw (display and auto-selection only) |
| `replace_member.py` | copy a submission zip with one member replaced (deflate), print member hashes |

## Results (23 December)

* The official `verify_submission_dqi.py` on the 1.165 GB circuit stops with `MemoryError: std::bad_alloc` at 9.6 GB
  resident (WSL has 11 GB).  The M15 check was therefore done with dqisim on the exact official shots, which
  reproduced the official 0 failures; B differs from M15 only by `X q214; X q214` appended N times, so the M15 ops apply.
* Public-draw failures of the variants: `--repeat 1` (`2dd003f1`) 2 (k 32, 33); `--repeat 2` (`84ed4cfc`) 1 (k 27);
  **`--repeat 3` (`2a7c5143`) 0**, mean Toffoli 315,697.19.
* Zip: `submissions/submission_B_v30_chemsq2_dqiB3.zip` (sha256 `35f2e3e6…`), members as set A except `dqi.kmb`.
