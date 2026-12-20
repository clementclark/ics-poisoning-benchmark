# Laptop runs for the revision

These runs fill every red **[...]** placeholder in the revised paper. Everything runs on your laptop
in the usual folder. Each step can be stopped with Ctrl+C and started again; finished runs are skipped.

## 1. Install the update (5 minutes)

1. Download `ics-update-revision-dec17.zip` from the project files.
2. Unzip it **over** your project folder `C:\Users\user\Downloads\CV\PhD\Experiments\ics-poisoning-benchmark`
   and choose "Replace the files in the destination". Your data and your old results are not touched.
3. In PowerShell:

```powershell
cd C:\Users\user\Downloads\CV\PhD\Experiments\ics-poisoning-benchmark
.\.venv\Scripts\Activate.ps1
pip install psutil --timeout 300 --retries 10
python scripts\12_causality_check.py
```

The last command should end with `ALL CHECKS PASSED`.

## 2. Run everything

```powershell
powershell -ExecutionPolicy Bypass -File .\run_revision.ps1
```

This runs eight steps in order of importance. To run a single step, add `-Step N`, for example
`-Step 2`. Rough times, based on your earlier runs (WADI is the slowest plant):

| Step | What | Reviewer points | Rough time |
| --- | --- | --- | --- |
| 1 | checks, environment, sample counts, channel-drift rule | B-R08, B-R09, A-R1.5, A-R1.8 | 15 min |
| 2 | **poison disjoint from the scored samples** (most important) | A-R1.1, A-R3.1, A-R3.3, B-R02 | 8–10 h |
| 3 | canary check + poisoned threshold window | A-R2.4, A-R1.2 | 4–6 h |
| 4 | budget by event length + lambda ablation | A-R1.3, A-R3.2 | 6–9 h |
| 5 | 99.5th-percentile check on SWaT and WADI | A-R1.7, B-R06 | 3–4 h |
| 6 | LSTM forecaster and USAD | A-R3.1 | 8–12 h |
| 7 | SWaT with all analyser channels kept | A-R1.5 | 2–3 h |
| 8 | PCA subspace test + runtime and memory | A-R3.9, B-R07 | 1 h |
| 9 | optimised bilevel attack on PCA | A-R3.2 | 30 min |

Step 9, the optimised attack on PCA that Reviewer 3 asked for, was added after you started; if `run_revision.ps1` is already running it will pick it up, and you can also run it on its own with `-Step 9`.

Altogether this is about two days of continuous laptop time. Steps 2 and 3 matter most. If time runs short,
send me the results after step 3 and I'll update the paper while the rest runs.

Step 7 needs the raw SWaT files in `data\raw\swat` (they should still be there). It saves a separate
file `data\processed\swat_ait.npz` and does not overwrite your normal SWaT data.

## 3. Send the results back

When the script finishes it creates `revision_results.zip` in the project folder. Upload that file
here. To send partial results early:

```powershell
powershell -ExecutionPolicy Bypass -File .\run_revision.ps1 -Step 9
```

## 4. After the runs

- Tag the code version on GitHub as `v1.1-revision` (the paper cites it).
- I'll fill in the placeholders, update the abstract, conclusion and response letter to match the results,
  and rebuild the PDF and the Overleaf zip.
