# Measure the master recipe's data mix

Trigger [baseline.yaml](baseline.yaml) with this PR comment

```text
cscs-ci run RECIPE=diagnostics/tag_mix/baseline
```

CI stages the data and pinned trainers. Each of the five jobs prints its CSV
and publishes `step_<sha>/tag-mix.csv` as a job artifact. The jobs only consume
loader batches. They skip training, network conversion and games. Each run
starts fresh, even if an earlier pipeline has already produced a report.

For a local run from the nettest root with the production data and trainer cache, use

```sh
python diagnostics/tag_mix/report.py > tag-mix.csv
```

The local diagnostic uses Python 3, PyYAML, Git and a C++20 compiler.
It expects uncompressed files under `data/` and each trusted trainer checkout at
`scratch/packages/trainer/<sha>/nnue-pytorch/`. Change the roots with `--data`
and `--trainers`. Defaults match the four ranks and 64 workers per rank in
[Clariden](https://github.com/vondele/nettest/blob/163fec24/environments/clariden.yaml).
Use `--stage c4 --stage frozen` to select individual stages. No GPU is required.
Use the same storage and worker settings as training because read speed can
affect file selection.

[baseline.yaml](baseline.yaml) contains the loader inputs extracted from
[threats.yaml](https://github.com/vondele/nettest/blob/163fec24/threats.yaml).
Keep every repeated path. The prefix in `tag::path` is only a CSV label.
Bare paths count as `untagged`. The loader sees the original filenames and
uses its original source, ply, filter and shuffle logic. The patches add a
file index to the chunk and decoded entry in a temporary statistics build.
Each stage starts a fresh stream per rank and consumes two consecutive epochs.
The two main stages and the two final stages provide useful cross-checks since
each pair shares its file list.

The CSV gives counts and percentages per stage and tag for epochs 1, 2 and
both pooled. The denominator is all returned rows across ranks, before loss
weighting. Prefetched batches left in queues do not count. The first four
stages each consume 1,073,741,824 rows per epoch and frozen consumes 161,021,952.
Check the two epochs separately for startup effects. This measures loader
output without model compute, validation, checkpoint restores or GPU backpressure.
It cannot reproduce the timing of an individual historical training run.

Run the unit tests from the nettest root with
`python -m unittest discover -s diagnostics/tag_mix`.
