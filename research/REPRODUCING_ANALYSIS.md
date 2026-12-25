# Reproducing Honest Brainwaves

The analysis uses the existing Windows virtual environment and the local
OpenNeuro ds004504 v1.0.8 data. Generated tables, plots, manifests, and the
results report are written to the Git-ignored `outputs/` directory.

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.honest_brainwaves --data-dir data --output-dir outputs/honest_brainwaves
```

The program refuses to overwrite a non-empty output directory. It validates
the locked cohort, loads one derivative recording at a time with MNE, checks
finite values and protocol channels, derives K from the longest contiguous
valid-window runs, and stops if K is below five. It then writes a data
manifest, selected-window manifest, fixed feature table, participant-level
predictions, observed metrics, fake-label permutation metrics, plots, run
metadata, and a Markdown scientific report.

The output directory is ignored by Git. Raw data under `data/` and the
environment under `.venv/` are also ignored. No classifier tuning or feature
selection is performed.
