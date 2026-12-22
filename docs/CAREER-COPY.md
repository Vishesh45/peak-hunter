# Resume, LinkedIn and interview copy

Every number below is verified against the repo's own output by
`scripts/verify_claims.py`. Don't inflate them — the strength here is that
they're checkable.

---

## Resume — full version (projects section)

**Peak Hunter — Ontario industrial electricity peak detection** · *independent project*
`Python · scikit-learn · pandas · dynamic programming · statistical inference`

- Reconstructed 23 base periods of ground truth for Ontario's Industrial Conservation Initiative from **209,880 hours** of IESO demand data (2003–2026) and 2,016 station-months of Environment Canada weather; validated against the IESO's own published settlement results, reproducing **20 of 20 peak hours exactly** — every date, hour and rank.
- **Found and corrected a material error in my own first analysis** by building that validation: the IESO takes at most one peak hour per calendar day, a rule absent from their published backgrounder, which meant the five chargeable peaks fall on five separate days rather than clustering as the naive reconstruction implied.
- **Caught a second, silent error in my own data** by counting weather readings per station per year: three station IDs pointed to the wrong stations, so for 2003–2009 the "seven-city" temperature was really four cities and no check failed. Fixed the IDs against Environment Canada's station inventory, added a coverage test, re-ran everything and published the smaller corrected result.
- Modelled P(day finishes in the base period's top five) as a Poisson exceedance process integrated over the model's predictive distribution, then solved the **budgeted optimal-stopping problem by backward induction** — the threshold is the marginal value of an unspent alarm, not a tuned parameter.
- Backtested six curtailment policies walk-forward across **21 out-of-sample base periods**: the optimal-stopping policy captured **1.62 of 5 peaks on a three-event budget against 1.29** for the standard calendar heuristic, worth **$61,201 vs $35,984** annually per 5 MW of curtailable load.
- Quantified the result with **paired bootstrap intervals and permutation tests**, reporting the advantage at the strength the evidence supports: clear at two events a year (p = 0.007), probable but not proven at three (p = 0.11), gone by five — the finding being that the value of a good model is inversely proportional to how many shutdowns a plant can afford.
- Shipped it as a working tool, not a notebook: `peakhunter.today` pulls the live IESO Peak Tracker and the IESO's own demand forecast and returns a call/no-call decision. 25 tests, 98 published figures re-checked automatically, reproducible pipeline.

## Resume — compact version (two lines, for a one-pager)

**Peak Hunter — Ontario industrial electricity peak detection** · *independent project*
- Built a walk-forward detection system for the five hourly peaks that set an Ontario factory's Global Adjustment charge, from 209,880 hours of IESO and Environment Canada data; validated against the IESO's published results (**20/20 exact**) and solved the curtailment decision as a budgeted optimal-stopping problem, capturing **1.62 of 5 peaks vs 1.29 for the industry heuristic** ($61,201 vs $35,984/yr per 5 MW).
- Paired bootstrap inference showed the advantage is clear at two events a year (p = 0.007), probable at three (p = 0.11) and gone by five — Python, scikit-learn, dynamic programming, live operational CLI.

## One-line version (LinkedIn headline / summary)

> Built a detection system for the five hours a year that set an Ontario factory's electricity bill — then found the bug in my own analysis by validating it against the regulator's published results.

---

## LinkedIn post

> Five hours out of 8,760 decide a seven-figure line on an Ontario factory's power bill. I spent a while trying to find them, and the most useful thing I did was prove myself wrong.
>
> Under Ontario's Industrial Conservation Initiative, a large industrial customer's Global Adjustment charge is set by its share of provincial demand during the five highest-demand hours of the year. Shut down during those five hours and you pay a fraction of what an identical plant pays. Nobody knows which five until the year is over.
>
> I pulled 209,880 hours of IESO demand data going back to 2003, matched Environment Canada weather for seven Ontario stations, and rebuilt 23 years of ground truth.
>
> **My first version had a striking finding, and it was wrong.** I ranked each base period's hours and took the top five. That clustered them onto about two days a year — so, I concluded, a plant only needs two correct calls.
>
> Then I found the IESO publishes its own Peak Tracker and settlement tables. Checking against them: they take **at most one peak hour per calendar day.** It's not in their backgrounder. Rank raw hours and most of your "top five" lands on one scorching afternoon, because the hours either side of a daily peak are nearly as big.
>
> Under the real rule the five peaks fall on five different days, every year. You need five correct calls, not two. The problem is much harder than I'd said.
>
> The good news: once corrected, my pipeline reproduces **20 of 20** of the IESO's published peaks exactly — every date, hour and rank. The data was always right. The rule wasn't.
>
> What the corrected analysis found:
>
> **1. Ranking is hopeless.** The median gap between the 5th and 6th biggest day is 133 MW — 0.57% of system load. A good day-ahead model lands within 431 MW.
>
> **2. Expected value isn't enough.** "Call whenever the probability clears break-even" loses to a calendar rule of thumb. An alarm spent in June can't be spent in August, and that opportunity cost is the whole problem. Solved properly it's optimal stopping: the threshold is the marginal value of an unspent alarm, by backward induction.
>
> **3. The honest answer is conditional.** With paired bootstrap intervals, the advantage is clear at two events a year, probable at three, and gone by five. So: **the value of a good model is inversely proportional to how many shutdowns you can afford.** Curtail ten times a year and a calendar is fine. Curtail three times and this earns about 1.7 times as much.
>
> **Then I found a second mistake, in my own weather data.** Three station IDs pointed at the wrong stations, so for 2003–2009 my "seven-city" temperature was really four cities. Nothing errored; the weights quietly re-balanced. Fixing it made my headline smaller (about 1.7 times the rule of thumb, not nearly 2), and the smaller number is the one I publish.
>
> It also runs live — it pulls the IESO's Peak Tracker and their own demand forecast and tells you whether to curtail today.
>
> Code, validation fixtures and an interactive dashboard in the comments. All public data.
>
> #DataAnalytics #Manufacturing #Ontario #Python #EnergyManagement

---

## Interview talking points

**"Walk me through a project."**
Lead with the stakes: five hours out of 8,760 set the biggest line on a Class A
electricity bill, the decision is irreversible and costs production. Then the
turn — *my first analysis was wrong, and I caught it by validating against the
regulator's own published results.* Then the corrected finding and the number.
Most candidates present a project that worked. Presenting one that failed a
check you built yourself, and what that cost and bought, is rarer and lands
harder.

**"Tell me about a mistake."**
This is the answer. Be specific about the mechanism: I inferred the selection
rule from a plain reading of the regulations instead of testing it against
published outcomes. The lesson isn't "be careful" — it's that **any
reconstruction of someone else's process needs a ground truth you did not
construct yourself.** That's why the fixture of IESO's published peaks is now a
test that runs on every commit.

If they ask for another: the weather. Three station IDs were wrong, and because
the code re-weights over whichever stations report, nothing failed — the
"seven-city" temperature was four cities for 2003–2009. I found it by counting
readings per station per year instead of trusting that a file existing meant
data existing. The fix made my headline smaller, and I published the smaller
number. The lesson: **a silent fallback needs a test that measures what it
falls back to.**

**"What was technically hardest?"**
The decision rule. The obvious one — call when the probability beats break-even —
actually loses to a calendar heuristic, because it spends the budget on ordinary
June afternoons. The real structure is optimal stopping with a finite budget, so
the threshold has to be the marginal value of an unspent alarm, computed by
backward induction over the rest of the season. It's strict in June and relaxes
through September, which falls out of the arithmetic rather than being tuned.

**"How do you know it's real?"**
I don't, entirely, and the write-up says so. Twenty-one base periods is 21
observations. Paired bootstrap over base periods gives a clear advantage at two
events (p = 0.007), a probable one at three (p = 0.11) and nothing from five
up. One event is just under the line (p = 0.046), but that one moved from
0.20 when I corrected the holiday calendar, so I treat it as fragile. I report
all of it, including that fixing my weather data moved the three-event p-value
from 0.037 to 0.09 at the time.

**"What would you do differently?"**
Use archived weather forecasts instead of simulated forecast error. Model the
production cost as a distribution rather than one number. And find the
regulator's published outcomes *first* — before building anything.

**"Why does this matter to us?"** (manufacturing / Ontario employer)
Every Ontario Class A site faces this decision every summer. And the
transferable shape — rare-event detection under a hard operational budget with
asymmetric, irreversible costs — is the same as maintenance call-outs, quality
holds and expedited freight.

**If asked whether you did this at work:** say plainly it's an independent
project on public IESO and Environment Canada data, not your employer's.
Volunteering that distinction reads well.

---

## Before you publish

1. Replace `YOUR-GITHUB-USERNAME`, `YOUR-LINKEDIN` and the email in the `LINKS`
   block at the bottom of `site/index.html` — one place, the page updates itself.
2. Replace `github.com/<your-handle>/peak-hunter` in `dashboard/index.html` and
   the README.
3. `data/raw/` is gitignored — the repo stays small and `make data` refetches it.
4. Push, enable GitHub Pages on `/site`, and you have a live portfolio URL.
5. Run `make test` once after cloning to confirm the 20/20 validation still
   passes — if the IESO revises a base period, that test is what tells you.
