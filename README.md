# Poisoning ICS Anomaly Detectors: a Benchmark

Code for the paper *"Robust on One Plant, Vulnerable on Another: A Cross-Testbed Benchmark of Training-Data Poisoning in Industrial Control System Anomaly Detection"* (Computers & Security, under revision).

Industrial control system (ICS) anomaly detectors learn "normal" behaviour from historian data. This repository measures how much an attacker who can append a small amount of data to that history can blind the detector to a planned attack. It also tests three cheap defences.

| What | Options in this code |
| --- | --- |
| Datasets | `synthetic` (built in, for testing), `hai`, `swat`, `wadi` |
| Detectors | `pca` (reconstruction error), `iforest`, `ocsvm`, `hbos`, `knn`, `ae` (dense autoencoder), `lstm_ae`. Residual models normalise each sensor's error (median/IQR, as in GDN) and score a row by its 3 largest errors; all scores are smoothed over 3 rows |
| Attacks | `random`, `similarity` (baselines), `frog` (slow drift), `adaptive` (ours) |
| Budgets | 1%, 3%, 5%, 10% of training rows |
| Defences | `invariant_filter`, `reference_filter`, `trimmed_loss` |
| Metrics | event recall, share of target-attack rows flagged, time to detect, false alarms per day, event F1, point F1 (no point-adjust), AUC-PR, training and scoring time |

---

## Step-by-step guide

Commands are shown for **macOS / Linux**. On **Windows**, use PowerShell and the lines marked `# Windows`.

### Step 0: install the tools (once)

1. Install **Python 3.10–3.13** from <https://www.python.org/downloads/>. On Windows, tick "Add Python to PATH" during setup.
2. Install **Git** from <https://git-scm.com/downloads>.
3. Create a free GitHub account at <https://github.com> if you don't have one.

Check that both are installed:

```bash
python3 --version      # Windows: python --version
git --version
```

### Step 1: get the code and install the libraries

Unzip the folder you downloaded, then open a terminal inside it:

```bash
cd ics-poisoning-benchmark
python3 -m venv .venv                  # Windows: python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
python scripts/00_check_setup.py
```

You should see `OK` for every library. Run `source .venv/bin/activate` (Windows: `.venv\Scripts\Activate.ps1`) again each time you open a new terminal.

> If PowerShell refuses to activate the environment, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Step 2: run the smoke test (about 2 minutes)

This runs the whole pipeline on a small built-in simulated plant, so you can check that everything works before downloading real data.

```bash
bash run_smoke_test.sh
```

On Windows, run the six commands inside `run_smoke_test.sh` one by one.

When it finishes you will find CSV files and tables in `results/` and three PNG figures in `figures/`. **These synthetic numbers are only a software test. Do not put them in the paper.**

### Step 3: get the real datasets

The datasets are licensed by their owners. **Never upload them to GitHub.** The `.gitignore` file already blocks them.

**HAI (free, no form, start with this one)**

```bash
git lfs install                         # needs Git LFS: https://git-lfs.com
git clone https://github.com/icsdataset/hai /tmp/hai      # Windows: any folder you like
```

Copy the train and test CSV files of **one version** (we recommend `hai-22.04`) into `data/raw/hai/`. You should end up with files like `data/raw/hai/train1.csv` … `test1.csv` (`.csv.gz` also works). Don't mix files from different versions.

**SWaT and WADI (free, request form, can take up to 3 working days)**

1. Go to <https://www.sutd.edu.sg/itrust/itrust-labs/datasets> and use **Request dataset**.
2. When you get access, download:
   - SWaT (December 2015 version): the *Normal v1* and *Attack v0* files. Put them in `data/raw/swat/`. The file names must contain `Normal` and `Attack`. Excel files work, but converting to CSV first is much faster.
   - WADI (A2 version recommended, it has corrected labels): `WADI_14days...csv` and `WADI_attackdata...csv`. Put them in `data/raw/wadi/`.

Cite the dataset papers in your article (see `CITATIONS.md`).

### Step 4: prepare a dataset

```bash
python scripts/01_prepare_data.py --dataset hai --downsample 10
```

To leave out columns (for example setpoints that operators change, which can cause false alarms), add `--drop P1_PP04SP,P2_AutoSD,P2_ManualSD`. Compare the diagnosis (Step 4b) with and without, and report the choice in the paper.

This reads the raw files, removes constant columns, averages every 10 seconds into one row (laptop-friendly), and scales everything using training data only. Each training file is a separate recording period, so the last 20% **of each file** becomes validation data. The script prints the file names it found; check they are all there. Check the printout: it shows the number of attack events found. If it says 0, the label column was not recognised (see Troubleshooting).

### Step 4b: check the data before the long runs (2–5 minutes)

```bash
python scripts/01b_diagnose.py --dataset hai
```

It prints three things:

1. **Drift check**: how much validation and test data fall outside the training range. More than a few percent means the periods differ a lot.
2. **AUC-PR** for PCA, Isolation Forest and an autoencoder. This needs no threshold. It should be clearly above the "random guess" value printed next to it.
3. **A threshold table**: event recall, rows flagged and false alarms per day for alarm thresholds from the 95th to the 99.9th percentile of validation scores. Pick the quantile that catches a reasonable share of attacks with a few false alarms per day, and pass it to steps 5–7 with `--quantile` (default 0.995).

### Step 5: train the detectors on clean data (paper Table A, "clean" columns)

```bash
python scripts/02_run_clean.py --dataset hai --seeds 5 --quantile 0.995
```

Use the same `--quantile` in steps 5, 6, 7 and 8.

### Step 6: run the poisoning benchmark (RQ1–RQ3)

```bash
python scripts/03_run_poisoning.py --dataset hai --seeds 5
```

This is the long step. It runs every detector × attack × budget × seed (7 × 4 × 4 × 5 = 560 runs per dataset). Results are saved after every run, so **you can stop it with Ctrl+C and start it again later; it continues where it stopped.**

To try things quickly first:

```bash
python scripts/03_run_poisoning.py --dataset hai --seeds 1 --budgets 0.05 --detectors pca iforest ae --fast
```

### Step 7: run the defences (RQ4)

```bash
python scripts/04_run_defenses.py --dataset hai --budget 0.05 --seeds 5
```

### Step 8: make the tables and figures

```bash
python scripts/05_make_figures.py --dataset hai
```

This writes:

- `results/hai_tableA.md` and `.tex`: clean vs poisoned detection per detector (paste the `.tex` into your paper);
- `results/hai_tableB_defenses.md`: defences;
- `figures/hai_fig1_budget.png`: attack strength vs budget;
- `figures/hai_fig2_clean_vs_robust.png`: does clean accuracy predict robustness?;
- `figures/hai_fig3_defenses.png`: recall recovered vs false alarms.

Repeat steps 4–8 with `--dataset swat` and `--dataset wadi`.

### Step 9: put the project on your GitHub

1. On <https://github.com/new> create a repository named `ics-poisoning-benchmark`. Choose **Private** until the paper is accepted, and **don't** tick "Add a README".
2. In the terminal, inside the project folder:

```bash
git init
git add .
git status          # check: no files from data/raw/ may appear in the list
git commit -m "Initial benchmark code"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/ics-poisoning-benchmark.git
git push -u origin main
```

GitHub will ask you to sign in. It needs a *personal access token* instead of your password: <https://github.com/settings/tokens> → "Generate new token (classic)" → tick `repo`. Or install GitHub Desktop and use "Add existing repository".

3. After each set of experiments:

```bash
git add results figures
git commit -m "Results for HAI"
git push
```

4. When you submit the paper, make the repository public and add its link to the paper ("Code and data splits are available at …"). Reviewers value this.

---

## Paper figures

After step 05, `python scripts\06_paper_figures.py --dataset hai --quantile 0.999` writes the three figures used in the paper (per-detector budget curves, recall loss per detector, defences) to `figures\` as PNG and PDF.

## Rerun after a code update

Results from an older code version can't be mixed with new ones. In PowerShell, inside the project folder:

```powershell
New-Item -ItemType Directory -Force results\old | Out-Null
Move-Item results\*.csv, results\*.md, results\*.tex results\old -ErrorAction SilentlyContinue
Remove-Item data\processed\*.npz
```

Then start again from Step 4.

If an update only changes one attack, you don't need to start over: add `--redo` and name the attacks, and only those cells run again (the old file is kept as `.bak`):

```powershell
python scripts\03_run_poisoning.py --dataset hai --attacks frog adaptive --redo
```

## How long does it take?

Measured on the synthetic plant with a laptop CPU, the full smoke test takes about 1.5 minutes. Real datasets are larger. With `--downsample 10`, expect roughly:

| Step | HAI 22.04 (rough guess) |
| --- | --- |
| 02 clean, 5 seeds | 10–30 min |
| 03 poisoning, 5 seeds | 5–15 hours (can be split over several days) |
| 04 defences, 5 seeds | 2–5 hours |

These are estimates, not measurements. Run a `--fast --seeds 1` pass first to get your own timings. An NVIDIA GPU speeds up `ae`, `lstm_ae` and the adaptive attack. Free GPUs are available on Google Colab and Kaggle.

## Where each paper section comes from

| Paper | Code |
| --- | --- |
| Threat model (attacker appends recent data; target vs held-out attacks) | `src/attacks.py` (`split_events`, `poison`) |
| Process invariants and plausibility | `src/invariants.py` |
| Adaptive physics-consistent attack | `src/attacks.py` (`_adaptive`) |
| Defences | `src/defenses.py`, `trimmed_loss` in `src/detectors.py` |
| Evaluation protocol (time-ordered split, threshold on clean validation, event metrics) | `src/data.py`, `src/metrics.py`, `src/experiment.py` |

## Research notes (read before writing the paper)

- **Target vs held-out attacks.** For every seed, half of the test attacks are "target" attacks: the attacker builds poison for those. The rest are held out. `recall_target` measures attack success, and `recall_heldout` shows side-effects. Poison is built from the target attacks, so never report it as "detection of unseen attacks".
- **Event recall is lenient.** It counts an attack as caught after a single alarm, so it often doesn't move. `row_recall_target` (share of attack rows flagged) and `ttd_target_s` (time to detect) show the poisoning effect more clearly. Report all three.
- **What the smoke test already shows.** On the synthetic plant, random poisoning hurts kNN strongly but 94% of its poison rows break process invariants, so `invariant_filter` removes them. The adaptive attack causes a similar drop with only about 2% of poison rows breaking invariants. It cannot hide attacks that themselves break the plant's physics, though. This is the H2 story in the paper. Check whether it holds on real data.
- **The adaptive attack is an approximation.** It optimises the poison to cover the target attack (projected onto the invariants), look normal to a surrogate autoencoder, and change smoothly over time. It is not a full bilevel optimisation. A reviewer may ask for a stronger attack, such as gradient matching or influence functions. That is a good extension if you have time.
- **Thresholds** are set at the 99.9th percentile of validation scores (`quantile=0.999` in `src/experiment.py`). State this in the paper, and consider a sensitivity check with 0.99 and 0.9995.
- **Adding models.** USAD, TranAD or Anomaly Transformer would make the paper stronger. Wrap them in a class with `fit(X)` and `score(X)` and register it in `src/detectors.py`.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `No raw files found` | Check the file names in `data/raw/<dataset>/` against Step 3. |
| `attack events 0` after step 4 | The label column was not found. Open the test CSV, find the label column name, and add a check for it in `_find_label_column` in `src/data.py`. |
| Out of memory | Use `--downsample 20`, or run fewer detectors at a time with `--detectors`. |
| Very slow `ocsvm` / `knn` | They are trained on at most 10,000 / 20,000 rows (`MAX_FIT_ROWS` in `src/detectors.py`). Lower these numbers if needed. |
| `torch` won't install | Follow the selector at <https://pytorch.org/get-started/locally/> for your system, then re-run `pip install -r requirements.txt`. |

## License

Code: MIT (see `LICENSE`). The datasets are **not** included and remain under their owners' terms.


## Revision experiments (v1.1, December 2026)

Added for the reviewers of Computers & Security. Old results stay valid: every new option
defaults to the original protocol, and new runs go to new files `results/<dataset>_rev_*.csv`.

| Script | What it answers |
| --- | --- |
| `08_revision.py --exp disjoint` | poison disjoint from scored rows (`source=split`), noise-jittered copies, contiguous replay (`replay_seg`) |
| `08_revision.py --exp valpoison` | attacker also poisons the threshold (validation) window |
| `08_revision.py --exp budget` | frog / heuristic attack with budget in proportion to event length; lambda ablation |
| `08_revision.py --exp canary` | canary check: keep the previous model if detection of past attacks drops by 20% or more |
| `09_subspace.py` | principal angles between clean and poisoned PCA subspaces vs number of target events |
| `10_dataset_report.py` | rows per split, and a train-vs-validation drift rule for dropping channels (no test data) |
| `12_causality_check.py` | scores never depend on future rows; label alignment after 10-s aggregation |
| `13_cost.py` | training time, scoring time per sample, peak memory, hardware |
| `14_env_report.py` | library versions, code version and dataset shapes, written to `results/environment.txt` |

New detectors: `lstm_fc` (LSTM forecaster) and `usad` (USAD). New columns in every result row:
`auc_pr_target`, `poison_dist_ratio`, per-event `target_detected` / `target_shares` / `target_ttd_s`,
alarm-matched `row_recall_target_fa1/fa5` and `recall_target_fa1/fa5`, and `canary_rejected`.
`01_prepare_data.py --out NAME` saves a variant (for example SWaT with the analysers kept) without
overwriting the main file.
