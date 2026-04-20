# Paper build

## Files

- `paper.tex` — main document.
- `results.tex` — numeric placeholders (AA, BWT, etc). Update here when multi-seed results land.
- `references.bib` — verified bibliography (every entry checked against the actual publication).
- `figures/` — copied from `sdr-benchmark/results/`.
- `build.bat` — Windows build script.

## Build (Windows, MiKTeX)

```
cd paper
build.bat
```

Produces `paper.pdf`. MiKTeX will prompt the first time to install missing packages (natbib, algorithm, etc) — accept.

## Updating with multi-seed results

When `sdr-benchmark/results/cifar100_5seed/multi_seed.json` is produced:

1. Open `results.tex`.
2. Replace each `\GraphAA`, `\KNNAA`, `\EWCAA`, `\NaiveAA` with the new mean.
3. Fill in `\GraphAAStd` etc. with the stds (currently `--`).
4. Change `\NumSeeds{1}` to `\NumSeeds{5}` and `\SeedsList{42}` to `\SeedsList{42,43,44,45,46}`.
5. Rerun `build.bat`.

The paper body uses only the macros, so no prose needs editing for the number swap.

## Clean build

```
del paper.aux paper.bbl paper.blg paper.log paper.out paper.pdf
build.bat
```
