# Peak Hunter: start here

This folder is the whole project: the code, all the data, and the results.
Do the steps in order. Each one says what you should see. If you see something
different, copy the text on your screen and send it to Claude.

Time needed: about 20 minutes the first time.

---

## Step 1. Unzip and put the folder somewhere simple

**What it means:** a zip file is a folder squeezed into one file. Unzipping turns it back into a folder.

1. Right-click `PeakHunter.zip` → **Extract All…**
2. Choose a short path with no spaces, for example `C:\Projects\`
3. You should end up with `C:\Projects\peak-hunter\`, and inside it you should see `START_HERE.md`, `src`, `data`, `notebooks`.

**Watch out:** if you see `peak-hunter\peak-hunter\`, open the inner one in the next step.

## Step 2. Open the folder in VS Code

1. Open VS Code → **File → Open Folder…** → pick `C:\Projects\peak-hunter` → **Select Folder**.
2. If VS Code asks "Do you trust the authors?", click **Yes, I trust the authors**. (You do, because the code is yours.)
3. On the left you should see the file list, starting with `.vscode`, `data`, `dashboard`, `docs`…

## Step 3. Check Python in the terminal

**What it means:** the terminal is a window where you type commands instead of clicking.

1. In VS Code: **Terminal → New Terminal**. A panel opens at the bottom.
2. Type this and press Enter:

```
python --version
```

**Expected:** `Python 3.10` or a higher number (3.11, 3.12, 3.13…).

- If it says `Python was not found` or opens the Microsoft Store, try `py --version` instead.
  If `py` works, use `py` everywhere this guide says `python`.
- If the number is below 3.10, tell Claude before going on.

## Step 4. Install the libraries the project uses

**What it means:** libraries are free add-ons for Python. For example, `pandas` reads tables, and `matplotlib` draws charts.
The file `requirements.txt` lists all of them. This command installs everything on that list:

```
python -m pip install -r requirements.txt
```

**Expected:** many lines scroll past, and the last line starts with `Successfully installed…` or says
`Requirement already satisfied`. Either is fine. Yellow `WARNING` lines are fine too.
Red `ERROR` lines are not: send them to Claude.

Then install the piece that lets Jupyter run inside VS Code:

```
python -m pip install ipykernel
```

## Step 5. Run the setup-check notebook

**What it means:** a notebook is a file of small code blocks ("cells"). You run them one at a time and see each result straight underneath.

1. On the left, open `notebooks` → `00_setup_check.ipynb`.
2. Top right, click **Select Kernel** → **Python Environments** → choose the same Python as in Step 3.
3. Click the first code cell and press **Shift + Enter**. Repeat for each cell.
4. Under each cell, compare the result with its **Expected** line.

**Expected by the end:** `All libraries found`, `hourly rows: 209,880`, `daily rows: 8,746`,
`115 peak hours across 23 years`, and a dotted chart where the dots climb to the right.

## Step 6. Run the tests

**What it means:** tests are small automatic checks the project runs on itself. For example, one checks that hour 17 really means 4 to 5 p.m.

**Close the terminal and open a new one first** (the trash-can icon, then **Terminal → New Terminal**).
A fresh terminal picks up the project's settings. Then:

```
python -m pytest tests -q
```

**Expected:** a row of dots, then `25 passed`.

## Step 7. Check every number in the docs

This checks all 98 numbers used in the docs and the README against the data:

```
python scripts\verify_claims.py
```

**Expected:** a list of lines starting `PASS`, ending with `all claims verified against the data`.

## Step 8 (optional). Rebuild everything from the raw data

This step redoes the whole project, from raw files to final results, then runs both checks again.
It does not download anything. It can take several minutes, mostly in the "Model" step.

```
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

**Expected:** blue headings for each step, then green `ALL DONE`.

---

## What's in the folder

| Folder or file | What it is |
|---|---|
| `data\raw\ieso` | Raw data from the IESO: hourly Ontario demand (one file per year, 2003 to 2026), market prices, fuel mix, Class A demand and Global Adjustment costs |
| `data\raw\weather` | Raw hourly weather from Environment Canada: 7 Ontario cities (Toronto, Ottawa, Hamilton, London, Windsor, Waterloo, Sudbury), one file per city per month |
| `data\csv\hourly.csv` | **Clean table, one row per hour** (209,880 rows). Open in Excel or Power BI |
| `data\csv\daily.csv` | **Clean table, one row per day** (8,746 rows). Best one to start Power BI with |
| `data\csv\top5_hours.csv` | The answer key: each year's 5 peak hours |
| `data\csv\policy_comparison.csv` | Results: each shutdown rule against the calendar rule |
| `data\processed\` | The same tables in a faster format (parquet) that the code uses |
| `src\peakhunter\` | The code, one file per step |
| `notebooks\` | Notebooks for learning. Start with `00_setup_check.ipynb` |
| `reports\figures\` | Finished charts (PNG) |
| `dashboard\index.html` | The interactive dashboard. Double-click to open it in a browser |
| `README.md` | The project write-up for GitHub |
| `CLAUDE.md` | Notes for Claude Code, so it understands the project when you start it here |
| `run_all.ps1` | Rebuilds everything (Step 8) |

## Power BI Desktop (free version)

**Get Data → Text/CSV →** `data\csv\daily.csv` **→ Load.**
A good first chart: a scatter chart with `temp_max` on the X axis and `peak_mw` on the Y axis.
It's the same chart as the last cell of the notebook. The free version has every chart type;
it just can't publish online.

## Claude Code (for later)

When you're ready, open a terminal in this folder and start Claude Code there.
It will read `CLAUDE.md` first, so it already knows what the project is and how you like explanations.
