# Peak Hunter

**Five hours out of 8,760 set a large Ontario plant's Global Adjustment charge for a whole year. Peak Hunter decides which afternoons to shut down to land on them, and is honest about when that is worth it.**

*By Vishesh Patel. Python, pandas, scikit-learn; public IESO and Environment Canada data.*

> **In one minute.** For a plant that can switch off 5 MW and afford three shutdowns a year, the decision rule here would have earned about **$61,000 a year against $36,000** for the usual "hot weekday" rule of thumb (1.7×), backtested over 21 years. The edge is statistically clear at two shutdowns a year, probable but not proven at three, and gone by about eight. Before any modelling, the pipeline reproduces the IESO's own published peak hours **20 out of 20**.

Ontario's [Industrial Conservation Initiative](https://www.ieso.ca/en/sector-participants/settlements/global-adjustment-and-peak-demand-factor) sets a large industrial customer's Global Adjustment charge from its share of provincial demand during the **five highest-demand hours** of a 1 May – 30 April base period. In 2025-26 every 5 MW a plant drew during those five hours cost it about $175,000 over the following year; for a 50 MW plant, about ten times that. Nobody knows which five hours they are until the year is over, the decision has to be made each morning, it cannot be reversed, and every curtailment called costs production.

Built on **209,880 hours** of IESO demand (2003–2026), 2,016 station-months of Environment Canada weather (seven stations, every month), and IESO's Global Adjustment cost workbooks. **23 base periods** of ground truth; **21 scored out-of-sample**.

### A year in the life: summer 2023

The same 5 MW plant, three shutdowns to spend, deciding each morning with only what was known that morning:

| Date (2023) | Weather | Calendar rule of thumb | Peak Hunter (optimal stopping) |
|---|---|---|---|
| Thu 1 June | 31 °C | Shut down | Wait (18% chance of a top-five day: too early in summer) |
| Fri 2 June | 31 °C | Shut down | Wait (32%) |
| Wed 5 July | 31 °C | Shut down (last one) | Shut down (83%) |
| Tue 5 September | 32 °C | Nothing left | Shut down (98%) |
| Wed 6 September | 30 °C | Nothing left | Shut down (99%) |

When the base period closed on 30 April 2024, the five peak hours were (summer wall-clock times):

| Rank | Hour | Ontario demand | Calendar | Peak Hunter |
|---|---|---|---|---|
| 1 | 5 Sep, 5–6 p.m. | 23,713 MW | – | **caught** |
| 2 | 6 Sep, 5–6 p.m. | 22,966 MW | – | **caught** |
| 3 | 5 Jul, 6–7 p.m. | 22,686 MW | **caught** | **caught** |
| 4 | 6 Jul, 12–1 p.m. | 21,882 MW | – | – (outside the afternoon window) |
| 5 | 4 Sep, 6–7 p.m. | 21,725 MW | – | – (Labour Day) |

**Peak Hunter: 3 of 5 peaks, 3 of 3 shutdowns on target, about $159,000 net. Calendar rule: 1 of 5, 1 of 3, about $29,000.** With three shutdowns, three is the most anyone could catch, so in 2023 the rule matched perfect hindsight. That is a good year, not a typical one: across all 21 years it averages 1.62 peaks against 1.29, and wins 9, ties 6 and loses 6 (see [Results](#results)).

---

## It starts with getting it wrong

The first version of this analysis ranked the base period's hours by demand and took the top five. That produced a striking finding: the five peak hours clustered onto a median of two calendar days, so a plant needed only two correct calls a year.

It was an artifact. **The IESO takes at most one peak hour per calendar day.** Rank raw hours and most of the "top five" lands on a single scorching afternoon, because the hours either side of a daily peak are nearly as large. The rule is not stated in the ICI backgrounder; it is visible in the data the IESO publishes.

The correction inverts the headline. The five peak hours fall on **five different days, every year, by construction**. A plant needs five correct calls, not two. The problem is considerably harder than the first version claimed.

### Validation

The fix is pinned down rather than asserted. `tests/fixtures/ieso_official_peaks.csv` holds the IESO's own published peaks, and the pipeline is checked against them on every run:

| Base period | Published | Reproduced exactly | Source |
|---|---|---|---|
| 2024-25 | 5 | **5 / 5** | IESO / Save on Energy fact sheet |
| 2025-26 | 5 | **5 / 5** | IESO Global Adjustment PDF |
| 2026-27 (live, as of 11 Dec 2026) | 10 | **10 / 10** | IESO ICI Peak Tracker |

![Reproducing the IESO's published peaks](reports/figures/02_validation.png)

**20 of 20 — every date, every hour, every rank.** The demand data was always right; only the selection rule was wrong, and the validation both caught the error and proved the rest of the pipeline sound.

Two data problems surfaced on the way, each documented in code:

- The IESO's own `ICIDemand` file carries **7 corrupted hours out of the 40,403 it shares with the Hourly Demand Report**: four report almost exactly half the true demand and three are 8–35% low. `build._guard_ici_series` discards any hour more than 2% away from the Hourly Demand Report, which otherwise matches it exactly.
- On 24 July 2025 the IESO's file is missing hour 19 and distorted at 18 and 20, and **their published peak for that day is hour 17** — the highest hour present in *their* data, not the highest that occurred. Substituting the cleaner Hourly Demand Report "corrects" their data and produces a different answer from the one they settled on. Since the object is to anticipate the IESO's determination, their series wins where it exists.

---

## Why ranking is hopeless

| | |
|---|---|
| Median margin, 5th vs 6th highest **day** | **133 MW (0.57%)** |
| Median days within 500 MW of 5th place | **3** |
| Day-ahead model error (MAE, out-of-sample) | **431 MW** |
| Ratio of forecast error to deciding margin | **~3.2x** |

![Fifth place is decided by a rounding error](reports/figures/01_margin.png)

A model accurate to roughly 2% of system load is a good model, and still nowhere near good enough to rank day 5 against day 6. Treating this as "predict demand, pick the top five" solves a problem that cannot be solved.

![When the peaks land](reports/figures/03_when.png)

- **89.6%** of peak hours fall in hours ending 15–20, i.e. 14:00–20:00 EST (3 to 9 p.m. on a summer wall clock)
- **97.4%** fall on a workday
- **87.8%** fall June–September — but **14 of 115** did not. Eighteen of 23 base periods had all five peaks in summer; five did not. The worst is **2004-05**, where **all five** fell in December and January at −13 °C to −19 °C — a summer-only rule captures **nothing** that year. **2014-15** is next: three of five in Jan–Feb at −18 °C to −20 °C.

## The decision statistic

A high forecast is not the question. The question is whether today will *still* be a top-five day once the rest of the season has had its turn.

For a day with predictive distribution `N(ŷ, σ)`: days already past are known, so competitors above any level `y` are counted exactly; days still to come each exceed `y` with a probability read from that month's history, and the count of future exceedances is approximated as `Poisson(λ(y))`. The result is integrated over the day's own predictive distribution — which is also what repairs the scale mismatch between shrunken predictions and the actual demand being ranked.

```
P(top-k today) = ∫ φ((y−ŷ)/σ)/σ · P(Poisson(λ(y)) ≤ k−1−n_above_seen) dy
```

In June `λ` is large because most of the summer is ahead, so even a hot day scores low. By September `λ` has collapsed and an identical forecast scores high. Once five bigger days have happened the probability is zero.

## Why expected value is not enough

The obvious rule — call whenever that probability clears break-even — edges the calendar rule at small budgets but **loses to it badly at larger ones**. With five slots instead of two, many ordinary June afternoons clear break-even, the budget is gone by July, and the policy nets $39,979 against the heuristic's $73,824 at a seven-event budget.

Calling today costs more than the production lost. It also consumes an alarm that cannot be spent later, and that opportunity cost *is* the problem. The correct threshold is the **marginal value of an alarm**, from backward induction over the rest of the base period:

```
V(b, t) = E_p[ max( p + V(b−1, t+1),  V(b, t+1) ) ]

call today  ⟺  p_t  >  V(b, t+1) − V(b−1, t+1)
```

Strict in June when alarms are scarce; collapsing toward zero by late September, when an unspent alarm is worth nothing. No tuned parameter.

## Results

**At a three-event budget** — what a plant running to schedule can absorb:

| Policy | Peaks captured (of 5) | Events called | Net benefit / yr |
|---|---|---|---|
| Fixed forecast threshold | 0.86 | 1.4 | $28,522 |
| Calendar rule of thumb | 1.29 | 2.9 | $35,984 |
| Expected value (greedy) | 1.33 | 2.9 | $41,972 |
| Budgeted sequential | 1.48 | 3.0 | $49,021 |
| **Optimal stopping** | **1.62** | **2.7** | **$61,201** |
| Perfect hindsight | 2.95 | 3.0 | $136,311 |

![Capture against disruption, and net benefit](reports/figures/04_frontier.png)

### How much of this is signal?

Twenty-one base periods is twenty-one observations. Every comparison is a paired bootstrap within base period, with a paired permutation p-value.

| Budget | Advantage over calendar | 95% CI | p | Record |
|---|---|---|---|---|
| 1 | **+$13,275** | [+1,890, +25,146] | **0.046** | 7W–1L–13T |
| 2 | **+$28,714** | [+10,049, +48,364] | **0.007** | 10W–2L–9T |
| 3 | +$25,218 | [−2,939, +55,408] | 0.110 | 9W–6L–6T |
| 5 | +$8,116 | [−19,762, +38,455] | 0.609 | 8W–9L–4T |
| 7 | +$1,697 | [−25,138, +31,456] | 0.914 | 7W–10L–4T |
| 10 | −$7,440 | [−32,879, +22,096] | 0.631 | 8W–12L–1T |

**The advantage is clear at two events, just under the line at one, probable but not proven at three, and gone by five; at ten the calendar is ahead on average.** Every budget from one to seven shows a positive average; budgets one and two clear the 5% line, budget one only just — its p-value moved from 0.20 to 0.05 when the holiday calendar was corrected, so it is the less robust of the two. At three the interval only just reaches below zero. That is the finding, stated at the strength the evidence supports:

> **The value of a good model shrinks as the number of shutdowns you can afford grows.** A site that can curtail ten times a year should use a calendar and save the effort. A site that can curtail three times earns about 1.7 times as much with the model, and the fewer shutdowns it can afford, the more the choice matters.

### Does it survive a real weather forecast?

![The forecast-quality story](reports/figures/05_sensitivity.png)

Re-running the entire chain with temperature forecast error injected, at a three-event budget:

| Forecast error (MAE) | Optimal stopping | Calendar | Advantage |
|---|---|---|---|
| 0 °C (perfect) | $61,201 | $35,984 | 1.70x |
| 1.0 °C | $65,429 | $35,984 | 1.82x |
| **1.5 °C (realistic)** | **$66,360** | $35,984 | **1.84x** |
| 2.5 °C (poor) | $52,834 | $35,984 | 1.47x |

The advantage survives realistic forecast error and shrinks with a poor one. Differences between adjacent noise levels are within the noise of 21 base periods and should not be read as a trend.

### Live check: 2026-27 so far

Run on the current base period with no look-ahead (`notebooks/09_this_year`), the pipeline's five highest hours match the IESO's live Peak Tracker 5 of 5. At three events, both the calendar rule and optimal stopping caught **2 of 5** peaks: a tie. Optimal stopping skipped 3 July to wait for a hotter day, caught 13 July instead, then had no alarm left for 14 July, the year's highest hour. Provisional until the base period closes on 30 April 2027.

### Model choice, earned rather than asserted

| Model | MAE (MW) | RMSE (MW) |
|---|---|---|
| **Gradient boosting** | **431** | 566 |
| Random forest | 504 | 667 |
| Ridge | 538 | 669 |
| Mean baseline | 1,807 | 2,185 |

## The other reason to curtail

Ontario's grid is low-carbon on average and emphatically not at the margin. From IESO fuel-mix data, 2015–2026:

- Gas supplies **24% of generation during the top-five hours against 14% on an average summer hour** — 3,073 MW of the increment, more than every other fuel combined
- Regressing hourly gas output on demand gives **0.515 MW of gas per MW of demand** (R² = 0.58)
- At a gas intensity of 0.45 t CO₂e/MWh that is **0.232 t CO₂e avoided per MWh curtailed** — roughly 7 tonnes for a 5 MW site over the six-hour curtailment window

## It also runs

Everything above is a backtest. `peakhunter.today` is the part a plant runs at eight in the morning — it pulls the live ICI Peak Tracker, the IESO's own Adequacy demand forecast and the realised peaks, and returns a decision. Example output from 15 December 2026:

```
$ python -m peakhunter.today --budget-remaining 3 --curtailable-mw 5

  PEAK HUNTER — Tuesday 15 December 2026
  base period 2026-27 · 53 at-risk days remain

  IESO forecast peak                19,788 MW at HE18
  current 5th-highest               23,833 MW
  gap to the bar                    -4,045 MW

  P(today finishes top five)        0.0%
  threshold to beat                 33.9%
  expected value of calling         $-12,000

  >>> DO NOT CURTAIL
```

## Economics

Parsed from IESO's published workbooks, not assumed.

- Class A Global Adjustment pool, 2015–2025: **$864M – $2,402M**, mean **$1,574M/yr**
- Saving per captured peak hour, 5 MW curtailable: **≈$58,000**
- Default production cost per event: **$12,000** (editable in `config.py`)

## Data

| Source | What | Coverage |
|---|---|---|
| [IESO `Demand`](https://reports-public.ieso.ca/public/Demand/) | Hourly Ontario demand | 2003–2026, 209,880 hours |
| [IESO `ICIDemand`](https://reports-public.ieso.ca/public/ICIDemand/) | Official ICI peak-setting series | 2022–2026 |
| [IESO `ICIPeakTracker`](https://reports-public.ieso.ca/public/ICIPeakTracker/) | Official peaks, live base period | current |
| [IESO `Adequacy3`](https://reports-public.ieso.ca/public/Adequacy3/) | IESO's own demand forecast | forward-looking |
| [IESO `GenOutputbyFuelHourly`](https://reports-public.ieso.ca/public/GenOutputbyFuelHourly/) | Generation by fuel | 2015–2026 |
| [IESO data directory](https://www.ieso.ca/en/Power-Data/Data-Directory) | Global Adjustment cost by class | 2015–2025 |
| [ECCC climate data](https://climate.weather.gc.ca/climate_data/bulk_data_e.html) | Hourly weather, 7 stations | 2003–2026, 2,016 station-months |

**Timebase.** IESO publishes in Eastern Standard Time with no daylight saving shift (24 hour-ending labels per day; 8,784 rows in a leap year). ECCC bulk hourly data is Local Standard Time, also EST year-round for Ontario. The two join without a DST correction — asserted in `tests/` rather than assumed.

**Weather.** Population-weighted across seven airport stations using 2021 Census CMA populations, renormalised hour by hour over the stations reporting. ECCC retires and re-issues station IDs, so each city carries up to three IDs for 2003–2026, every one checked against ECCC's Station Inventory and every one at the same airport. A retired ID returns a full-size CSV of *empty rows* rather than an error, so files are validated on content, not size, and the downloader keeps whichever candidate has the most readings.

That renormalisation hid a real error for a long time. An earlier version listed wrong IDs for Ottawa, Waterloo and Sudbury and missed Windsor's 2014–2018 ID. Nothing failed: the weights quietly spread over the stations left, and the "seven-station" temperature was a four-station one for 2003–2009. Counting readings per station per year exposed it. Fixing it moved the headline at three events from $57,891 against $29,380 to $61,509 against $35,984, and the p-value from 0.037 to 0.093, so the write-up was corrected to the smaller claim. (A later holiday-calendar fix moved them again, to $61,201 and 0.110; see below.) `tests/` now pins coverage at seven stations in every year.

**Cleaning decisions.** Every problem found in the raw data, and what was done about it:

| Found | Evidence | Decision |
|---|---|---|
| Wrong IDs for Ottawa, Waterloo and Sudbury; Windsor's 2014–2018 ID missing | Stations reporting per hour averaged 4.0 in 2003–2009; ECCC Station Inventory | **Fixed**; `tests/` requires all seven stations in every year |
| 7 hours in `ICIDemand` more than 2% from the Hourly Demand Report | 40,396 of 40,403 shared hours agree within 2% | **Set aside** as gaps, like hours the IESO never published |
| 24 July 2025: `ICIDemand` missing hour 19, the day's true high | IESO's published peak for the day is hour 17 | **Kept the IESO's series**, gap included (filling it gave 19/20 against the published peaks) |
| 14 August 2003: 2,270 MW at hour 17 | The Northeast blackout; demand recovers over hours | **Kept**: a real event, and it cannot affect a daily maximum set before it began |
| 1 May 2025: hour 1 missing | One hour in May; that day ranks 329th of 365 | **Kept the base period** (`truth.complete_base_periods` tolerates 24 missing hours outside the peak months) |
| 30 April 2025 absent from `ICIDemand` | Whole day missing from the file | **Fell back** to the Hourly Demand Report for that day |
| 13 hours with no station reporting | Never more than two in a row | **Interpolated** (at most three hours either side; longer gaps stay missing) |
| Holiday calendar missed Good Friday, started Family Day before 2008, and had no weekend substitutes, so a hot 2 July 2018 counted as a working day | Ontario's nine ESA public holidays plus the August Civic Holiday, which most plants observe; the federal Holidays Act for Canada Day on a Sunday | **Fixed**; `tests/` pins the calendar. It moved the budget-1 p-value from 0.197 to 0.046 and budget 3 from 0.093 to 0.110: the marginal results are sensitive to small modelling choices |

## Reproducing

Needs **Python 3.11 or newer**. The published figures were produced with scikit-learn 1.9.1, pinned in `requirements.txt`; older versions build a slightly different model (see Limitations).

```bash
pip install -r requirements.txt
make all          # download -> build -> analyse -> figures
make test
```

On Windows (PowerShell), without `make`:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m peakhunter.download                              # about 375 MB of public data
powershell -ExecutionPolicy Bypass -File .\run_all.ps1    # build -> analyse -> figures -> checks
```

About 375 MB of public data. Downloads are idempotent: a file already on disk is not fetched again, so to refresh the year in progress, delete its files (`demand_<year>.csv`, `icidemand_<year>.csv`, `hoep_<year>.csv` and that month's weather files) before running the download. The raw files are not in this repository (see `.gitignore`); the download step fetches them.

### Learning notebooks

`notebooks/` walks through the project one step at a time, in plain language, each cell with the output it should give:

| Notebook | Step |
|---|---|
| `00_setup_check` | Python, libraries and data are in place |
| `01_get_the_data` | Where the data comes from, and how much there is |
| `02_clean_it` | Seven cleaning decisions and why |
| `03_join_it` | Power + weather, then hours into days |
| `04_check_the_truth` | Reproducing the IESO's published peaks, 20 of 20 |
| `05_forecast` | The walk-forward model and its error |
| `06_decide` | Odds, optimal stopping and the dollars |
| `07_visualize` | Three charts, one point each |
| `08_conclude` | Where it fails |
| `09_this_year` | The rule run live on 2026-27 so far |

## Layout

```
src/peakhunter/
  config.py        paths, sources, station weights, cost model
  download.py      idempotent fetchers with content validation
  build.py         tidy panels, timebase, ICI series selection and guards
  truth.py         one-per-day peak reconstruction + validation vs IESO
  economics.py     Class A GA pool parsing, saving per captured hour
  model.py         walk-forward day-ahead peak model
  probability.py   P(day finishes in the base period's top k)
  dp.py            backward induction for the marginal value of an alarm
  policies.py      six policies, budgeted backtest, dollar outcomes
  inference.py     paired bootstrap, permutation tests, model bake-off
  emissions.py     marginal emissions factor from fuel mix
  pipeline.py      full chain + forecast-error sensitivity
  today.py         live operational recommendation
  report.py        figures and dashboard export
```

## Limitations

- **21 base periods is 21 observations.** The intervals above are wide on purpose. Direction is consistent at low budgets; magnitude is not precise.
- A single site is assumed not to move provincial demand. At 5 MW against ~23,000 MW that holds; at fleet scale it would not, and ICI participation is itself part of why peaks have flattened.
- The option-value calculation uses an unconditional month-wise distribution of the top-k probability. A day's probability actually depends on how many bigger days have already happened; the approximation keeps it causal and cheap.
- Same-day weather is treated as a forecast in the backtest. The sensitivity analysis is the answer to that, not a disclaimer about it. The live tool sidesteps it by using the IESO's own forecast.
- **The marginal results depend on the modelling library.** Rebuilding with scikit-learn 1.5–1.7 (the newest a Python 3.10 machine can install) instead of 1.9.1 changes the model's daily forecasts by up to about 1,000 MW on some days. The main result holds (1.78× instead of 1.70× at three events; budget 2 still significant at p = 0.006), but budget 1 is no longer significant (p = 0.197), and the 2.5 °C sensitivity falls to 1.18×. Only the claims that survive both are stated as findings.
- The forecast-error sensitivity is a single random draw per noise level, which is why 1.0 °C and 1.5 °C come out slightly *above* the perfect-weather result.
- Production cost per event is one number for what is really a distribution across lines, shifts and order books.
- Pre-2022 base periods use the Hourly Demand Report rather than the official ICI series, which was not published then.
- The Class A Global Adjustment pool is available by calendar year from 2015. Each base period blends its two calendar years 8:4 (May–December, January–April); the ten base periods before 2015-16 borrow the 2015 pool ($1,096M), so their dollar figures describe what the decision rule would have been worth at 2015 prices, not what anyone was paid.

## Licence

MIT. Public data under the [IESO](https://www.ieso.ca/en/Terms-of-Use) and [ECCC](https://climate.weather.gc.ca/prods_servs/attachment1_e.html) terms of use.
