# TODOs

## Add markout_3600s (1-hour adverse-selection horizon)

**What.** Compute a 5th markout column at a 1-hour horizon (`markout_3600s`)
alongside the existing 1s / 10s / 60s / 10min horizons.

**Why.** The eng review locked scope to 4 horizons because the 5th ASOF
join consistently exhausts disk on a 16 GB RAM / 66-80 GB free disk laptop.
At the 3600s horizon the ASOF's per-left-row candidate density is high
enough that DuckDB spills more scratch than the machine can hold.
Completing the 5th horizon would:

- Round out the log-scale x-axis on the headline markouts-by-decile chart
  (currently 4 points 1s → 10min, would add 1 hour).
- Let us see whether maker stratification converges, widens, or inverts at
  the hour scale. Polymarket markets often resolve intra-hour, so this
  horizon partly measures "how well did makers predict imminent
  resolution." Interesting but not essential for the headline finding.

**Pros.** Complete 5-horizon scorecard, symmetric log scale on chart,
richer methodology discussion.

**Cons.** Requires bigger hardware (cloud VM with ≥200 GB scratch disk, or
an external SSD for `temp_directory`). Another ~60-90 min runtime.

**Context.** Four crashes on this laptop at runner.py stage 3 with 5 horizons.
Root cause: DuckDB ASOF hash table + probe-phase spill exceeded
`temp_directory` budget at the 3600s horizon on 327M-row (min-fills 5000)
and 482M-row (min-fills 1000) inputs. Staged-ASOF architecture works up
through 600s horizon reliably.

**How to revisit.** Either:
1. Spin up an AWS r6i.2xlarge (or similar) with a 300+ GB ephemeral disk,
   rsync `data/raw/quant.parquet`, add 3600 back to `HORIZONS` in
   `src/pmm/metrics/runner.py`, re-run `pmm metrics --source-file
   data/raw/quant.parquet --source-kind quant --engine duckdb --min-fills
   5000`, download only `data/cache/maker_scorecard.parquet`.
2. Plug an external SSD, symlink `data/.duckdb_tmp` to it, same code change,
   run locally overnight.

**Depends on.** Full 4-horizon pipeline must be shipping (this TODO is
optional polish).

**Effort.** Human: ~2 hours including cloud setup. CC+gstack: ~45 min end
to end if the VM is already provisioned.
