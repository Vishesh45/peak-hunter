"""Generate the self-contained interactive dashboard from processed results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from peakhunter import config as C  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "dashboard" / "index.html"


def compact() -> dict:
    P = C.PROCESSED
    bt = pd.read_parquet(P / "backtest.parquet")
    grid = (
        bt.groupby(["policy", "budget"])
        .agg(peaks=("peaks_captured", "mean"), calls=("calls", "mean"))
        .reset_index()
    )
    mt = pd.read_csv(P / "margins.csv")
    t5 = pd.read_csv(P / "top5_hours.csv", parse_dates=["ts"])
    per_bp = (
        bt[bt["budget"] == 3]
        .pivot_table(index="base_period", columns="policy",
                     values="peaks_captured")
        .reset_index()
    )
    fm = pd.read_csv(P / "peak_fuel_mix.csv")
    fm = fm[fm["peak_mw"].notna()]
    return {
        "grid": grid.round(3).to_dict("records"),
        "perBp": per_bp.round(2).to_dict("records"),
        "margins": mt[["base_period", "peak_1_mw", "peak_5_mw", "margin_5_6_mw",
                       "margin_5_6_pct", "days_within_500mw",
                       "mean_top5_mw"]].round(2).to_dict("records"),
        "sens3": pd.read_csv(P / "sensitivity_budget3.csv").round(1)
                   .to_dict("records"),
        # Round money columns only: rounding the whole frame destroyed
        # p-value precision (0.353 became 0.4).
        "cmp": pd.read_csv(P / "policy_comparison.csv")
                 .round({"mean_diff": 0, "median_diff": 0, "ci_lo": 0,
                         "ci_hi": 0, "p_value": 4, "win_rate": 3})
                 .to_dict("records"),
        "bake": pd.read_csv(P / "model_bakeoff.csv").round(1).to_dict("records"),
        "val": pd.read_csv(P / "official_validation.csv").to_dict("records"),
        "fuel": fm[["fuel", "peak_mw", "summer_mw", "peak_share",
                    "summer_share"]].round(3).to_dict("records"),
        "emis": pd.read_csv(P / "marginal_emissions.csv").round(4)
                  .to_dict("records")[0],
        "hours": t5["hour_ending"].value_counts().sort_index().to_dict(),
        "months": t5["ts"].dt.month.value_counts().sort_index().to_dict(),
        "winter": t5[~t5["ts"].dt.month.isin([6, 7, 8, 9])]
                    .assign(ts=lambda d: d["ts"].dt.strftime("%Y-%m-%d HE%H"))
                    [["base_period", "ts", "rank", "temp_c"]].round(1)
                    .to_dict("records"),
        # The backtest values each base period against its own peak level and
        # Global Adjustment pool, so the pooled means do not reproduce it.
        # Carry the realised figure instead, and scale it linearly with load.
        "savingPerHourAt5MW": float(bt["saving_per_hour_cad"].mean()),
        "meanPeakMw": float(mt["mean_top5_mw"].mean()),
        "poolMusd": 1574.03,
    }


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Peak Hunter — Ontario ICI peak-hour detection</title>
<meta name="claude:search" content="An interactive data-analysis dashboard on Ontario's Industrial Conservation Initiative, which sets a large factory's Global Adjustment electricity charge from the province's five highest demand hours each year. It validates its peak reconstruction against the IESO's own published results, shows why ranking the days is near impossible, and lets you move sliders for curtailable megawatts, event budget, production cost and weather forecast error to compare six curtailment policies in dollars with confidence intervals.">
<style>
:root{--ink:#14202b;--muted:#5f6b7a;--line:#e2e8f0;--bg:#fbfcfd;--card:#fff;
--accent:#b4462a;--blue:#2f6f9f;--green:#3f7a52;--sand:#c9a227;--grey:#94a3b8;
--pale:#c98f7a;--slate:#7c8aa0}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.6 ui-sans-serif,-apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1060px;margin:0 auto;padding:0 20px 70px}
header{border-bottom:1px solid var(--line);background:var(--card);padding:34px 0 28px;margin-bottom:26px}
h1{margin:0 0 6px;font-size:30px;letter-spacing:-.02em}
h2{font-size:19px;margin:38px 0 6px;letter-spacing:-.01em}
h3{font-size:12px;margin:0 0 10px;color:var(--muted);font-weight:600;
text-transform:uppercase;letter-spacing:.07em}
.sub{color:var(--muted);max-width:70ch;margin:0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:22px 0 8px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpi .v{font-size:24px;font-weight:650;letter-spacing:-.02em;line-height:1.15}
.kpi .l{color:var(--muted);font-size:12.5px;margin-top:3px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin-top:14px}
.lede{font-size:16.5px;max-width:76ch}
.lede b{background:#fdf0ea;padding:1px 4px;border-radius:3px}
.ctrl{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:20px}
label{display:block;font-size:13px;color:var(--muted);margin-bottom:7px}
label b{color:var(--ink);font-size:14px}
input[type=range]{width:100%;accent-color:var(--accent)}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:right;padding:7px 9px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.04em}
tr.win td{background:#fdf6f3;font-weight:600}
.sig{color:var(--green);font-weight:600}.nsig{color:var(--muted)}
.note{color:var(--muted);font-size:13px;margin-top:10px;max-width:78ch}
.flag{border-left:3px solid var(--accent);padding:12px 16px;background:#fdf6f3;
border-radius:0 8px 8px 0;margin-top:14px;max-width:78ch}
.good{border-left-color:var(--green);background:#f1f7f3}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}
.legend{display:flex;gap:15px;flex-wrap:wrap;font-size:12.5px;color:var(--muted);margin-bottom:6px}
svg{display:block;width:100%;height:auto;overflow:visible}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:760px){.grid2{grid-template-columns:1fr}}
.src{font-size:12.5px;color:var(--muted);border-top:1px solid var(--line);
margin-top:34px;padding-top:16px}
code{background:#eef2f6;padding:1px 5px;border-radius:4px;font-size:12.5px}
pre{background:#f6f8fa;border:1px solid var(--line);border-radius:8px;padding:14px;
overflow:auto;font-size:12.5px;line-height:1.5}
</style></head><body>
<header><div class="wrap">
<h1>Peak Hunter</h1>
<p class="sub">Five hours out of 8,760 set an Ontario factory's Global Adjustment
bill. This finds them — and shows when the hunt is worth the shutdown.</p>
</div></header>
<div class="wrap">

<p class="lede">Under Ontario's Industrial Conservation Initiative, a Class A
customer's Global Adjustment charge is set by its share of demand during the
province's <b>five highest-demand hours</b> of a 1 May&ndash;30 April base
period. Nobody knows which five until the year ends. Built on
<b>209,880 hours</b> of IESO demand (2003&ndash;2026) and Environment Canada
weather across <b>23 base periods</b>, 21 scored out-of-sample.</p>

<div class="kpis" id="kpis"></div>

<h2>It starts with getting it wrong</h2>
<div class="card">
<p>The first version ranked the base period's hours and took the top five. That
gave a striking result: the peaks clustered onto about two days a year, so a
plant needed only two correct calls.</p>
<p>It was an artifact. <b>The IESO takes at most one peak hour per calendar
day</b> &mdash; a rule absent from their backgrounder but plain in the data they
publish. Rank raw hours and most of the "top five" lands on one scorching
afternoon, because the hours either side of a daily peak are nearly as large.
Under the real rule the five peaks fall on <b>five different days, every
year</b>. A plant needs five correct calls, not two.</p>
<div id="valChart"></div>
<div class="flag good"><b>20 of 20.</b> Checked against the IESO's own published
peaks &mdash; their 2024-25 and 2025-26 settlement tables and the live 2026-27
Peak Tracker &mdash; the reconstruction reproduces every date, every hour and
every rank. The demand data was always right; only the selection rule was
wrong. The validation caught the error and proved the rest of the pipeline
sound.</div>
</div>

<h2>Why ranking is hopeless anyway</h2>
<div class="card">
<div class="grid2">
<div><h3>Margin between the 5th and 6th highest day</h3><div id="marginChart"></div></div>
<div><h3>Hour ending (EST) of the peak hours</h3><div id="hourChart"></div></div>
</div>
<p class="note">The median gap between fifth and sixth place is
<b>133&nbsp;MW &mdash; 0.57% of system load</b>, while a good day-ahead model
lands within 431&nbsp;MW. The forecast error is more than three times the
deciding margin. Meanwhile 89.6% of peak hours fall in hours ending 15 to 20 (2 to 8 p.m.) and
97.4% on a workday, so the <em>timing</em> is nearly solved and the <em>day</em>
is the whole problem.</p>
</div>

<h2>Your plant, your numbers</h2>
<div class="card">
<div class="ctrl">
<div><label>Curtailable load <b id="mwL">5 MW</b></label>
<input type="range" id="mw" min="1" max="30" step="1" value="5"></div>
<div><label>Events you can call per year <b id="bgL">3</b></label>
<input type="range" id="bg" min="1" max="12" step="1" value="3"></div>
<div><label>Production cost per event <b id="ceL">$12,000</b></label>
<input type="range" id="ce" min="0" max="60000" step="1000" value="12000"></div>
<div><label>Weather forecast error <b id="nzL">1.5 °C</b></label>
<input type="range" id="nz" min="0" max="3" step="1" value="2"></div>
</div>
<table style="margin-top:20px"><thead><tr>
<th>Curtailment policy</th><th>Peaks captured</th><th>Events called</th>
<th>GA avoided</th><th>Production cost</th><th>Net / yr</th><th>CO₂e avoided</th>
</tr></thead><tbody id="rows"></tbody></table>
<p class="note" id="verdict"></p>
<p class="note" style="font-size:12px">Captures and call counts come from the
walk-forward backtest; forecast-error scaling is interpolated from the measured
three-event runs, so figures away from that point are close approximations
rather than exact backtest output.</p>
</div>

<h2>Capture against disruption</h2>
<div class="card">
<div class="legend" id="legend"></div>
<div id="frontier"></div>
<p class="note">Below roughly four events a year the optimal-stopping policy
captures more than anything else tested. Above that, a calendar rule of thumb
brute-forces its way to the same place.</p>
</div>

<h2>How much of this is signal?</h2>
<div class="card">
<p class="note" style="margin-top:0">Twenty-one base periods is twenty-one
observations. Every comparison below is a paired bootstrap <em>within</em> base
period, with a paired permutation p-value. Advantage of optimal stopping over
the calendar rule, in net dollars per year:</p>
<table><thead><tr><th>Event budget</th><th>Advantage</th><th>95% CI</th>
<th>p</th><th>Record</th></tr></thead><tbody id="ciRows"></tbody></table>
<div class="flag"><b>The advantage is clear at two events, just under the
line at one, probable but not proven at three, and gone by five.</b> Budget one
only just clears the 5% line, and moved when the holiday calendar was fixed. Which gives the conclusion worth leading with: <b>the value of a good
model is inversely proportional to how many shutdowns you can afford.</b> A site
that can curtail ten times a year should use a calendar and save the effort. A
site that can curtail three times earns about 1.7 times as much.</div>
</div>

<h2>Does it survive a real weather forecast?</h2>
<div class="card">
<div id="sensChart"></div>
<p class="note">Re-running the whole chain with temperature forecast error
injected, at a three-event budget. The advantage holds at
<b>1.8x under a realistic 1.5&nbsp;°C error</b>. Differences between adjacent
noise levels sit inside the noise of 21 base periods and should not be read as
a trend.</p>
</div>

<h2>The other reason to curtail</h2>
<div class="card">
<div class="grid2">
<div><h3>Generation at the peak hours vs an average summer hour</h3>
<div id="fuelChart"></div></div>
<div><h3>What that means</h3>
<p class="note" style="margin-top:0" id="emisNote"></p>
<div id="monthChart"></div></div>
</div>
<div class="flag"><b>2004-05 breaks the summer rule completely.</b>
<b>All five</b> of that base period's peak hours landed in December and January,
between &minus;12&nbsp;&deg;C and &minus;18&nbsp;&deg;C &mdash; a summer-only
policy captures <b>nothing at all</b> that year. 2014-15 is next worst, with
three of five in January and February. Eighteen of 23 base periods had all five
peaks in summer, so the risk is rare and total.</div>
</div>

<h2>It also runs</h2>
<div class="card">
<p class="note" style="margin-top:0">Everything above is a backtest. This is the
part a plant runs at eight in the morning &mdash; it pulls the live IESO Peak
Tracker, the IESO's own Adequacy demand forecast and the realised peaks, and
returns a decision.</p>
<pre>$ python -m peakhunter.today --budget-remaining 3 --curtailable-mw 5

  PEAK HUNTER — Saturday 12 December 2026
  base period 2026-27 · 55 at-risk days remain

  IESO forecast peak                18,266 MW at HE18
  current 5th-highest               23,833 MW
  gap to the bar                    -5,567 MW

  P(today finishes top five)        0.0%
  threshold to beat                 33.9%
  expected value of calling         $-12,000

  &gt;&gt;&gt; DO NOT CURTAIL</pre>
</div>

<h2>Every base period, three-event budget</h2>
<div class="card"><table><thead><tr>
<th>Base period</th><th>Peak 1</th><th>Peak 5</th><th>5th&ndash;6th margin</th>
<th>Days within 500 MW</th><th>Calendar</th><th>Optimal stopping</th>
<th>Hindsight</th>
</tr></thead><tbody id="bpRows"></tbody></table>
<p class="note">Peak hours captured out of five. Early base periods are
training-only and carry no out-of-sample score.</p></div>

<div class="src">
<b>Sources.</b> IESO public reports — hourly Ontario demand 2003–2026, the
official ICI Ontario Demand series, the ICI Peak Tracker, Adequacy demand
forecasts, generation by fuel type, and Global Adjustment cost by class.
Environment and Climate Change Canada — hourly climate data, seven Ontario
stations, 2,016 station-months. Walk-forward validation throughout: every base
period is scored by a model trained only on base periods that ended before it.
Code, validation fixtures and full method:
<code>github.com/&lt;your-handle&gt;/peak-hunter</code>
</div>
</div>
<script>
const D = __DATA__;
const F = n => '$' + Math.round(n).toLocaleString();
const POL = [['oracle','Perfect hindsight','var(--green)'],
  ['optimal_stopping','Optimal stopping (this work)','var(--accent)'],
  ['expected_value','Expected value (greedy)','var(--pale)'],
  ['sequential','Budgeted sequential','var(--slate)'],
  ['calendar','Calendar rule of thumb','var(--grey)'],
  ['fixed','Fixed forecast threshold','var(--sand)']];
const NOISE = [0,1,1.5,2.5];

document.getElementById('kpis').innerHTML = [
  ['20 / 20','IESO published peaks reproduced'],
  ['133 MW','median margin deciding 5th place'],
  ['0.57%','that margin as a share of system load'],
  ['431 MW','day-ahead model error, out-of-sample'],
  ['5 days','hold the five peak hours, always'],
].map(([v,l])=>`<div class="kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join('');
document.getElementById('legend').innerHTML = POL.map(([,l,c])=>
  `<span><i class="dot" style="background:${c}"></i>${l}</span>`).join('');

// ---------- scenario table ----------
function scaled(noise, policy, budget){
  const base = D.grid.find(g=>g.policy===policy && g.budget===budget);
  if(!base) return {peaks:0, calls:0};
  const s = D.sens3.filter(r=>r.policy===policy);
  const a = s.find(r=>Math.abs(r.forecast_noise_c)<1e-9);
  const b = s.find(r=>Math.abs(r.forecast_noise_c-noise)<1e-9);
  // Forecast error changes both what a policy catches and how often it fires,
  // so scale calls as well as captures, from the measured budget-3 run.
  const fp = (a&&b&&a.peaks_captured>0) ? b.peaks_captured/a.peaks_captured : 1;
  const fc = (a&&b&&a.calls>0) ? b.calls/a.calls : 1;
  return {peaks: base.peaks*fp, calls: base.calls*fc};
}
function render(){
  const mw=+mwEl.value, budget=+bgEl.value, ce=+ceEl.value, noise=NOISE[+nzEl.value];
  mwL.textContent=mw+' MW'; bgL.textContent=budget;
  ceL.textContent=F(ce); nzL.textContent=noise+' °C';
  const perHour = D.savingPerHourAt5MW * (mw/5);
  const tPerMwh = D.emis.t_co2_per_mwh_curtailed;
  const out = POL.map(([k,label,col])=>{
    const {peaks,calls} = scaled(noise,k,budget);
    const ga=peaks*perHour, cost=calls*ce;
    return {k,label,col,peaks,calls,ga,cost,net:ga-cost,co2:calls*mw*5*tPerMwh};
  });
  const best = Math.max(...out.filter(o=>o.k!=='oracle').map(o=>o.net));
  rows.innerHTML = out.map(o=>`<tr class="${o.net===best?'win':''}">
    <td><i class="dot" style="background:${o.col}"></i>${o.label}</td>
    <td>${o.peaks.toFixed(2)} / 5</td><td>${o.calls.toFixed(1)}</td>
    <td>${F(o.ga)}</td><td>${F(o.cost)}</td><td>${F(o.net)}</td>
    <td>${o.co2.toFixed(1)} t</td></tr>`).join('');
  const os=out.find(o=>o.k==='optimal_stopping'), cal=out.find(o=>o.k==='calendar');
  const m = cal.net>0 ? (os.net/cal.net).toFixed(1)+'x' : 'far more';
  verdict.innerHTML = `At ${mw} MW curtailable, ${budget} event${budget>1?'s':''} a year
    and a ${noise} °C forecast error, optimal stopping nets <b>${F(os.net)}</b>
    against <b>${F(cal.net)}</b> for the calendar rule &mdash; ${m}.
    Perfect hindsight would net ${F(out[0].net)}.`;
  drawFrontier();
}
const $=id=>document.getElementById(id);
const mwEl=$('mw'),bgEl=$('bg'),ceEl=$('ce'),nzEl=$('nz'),rows=$('rows'),
  verdict=$('verdict'),mwL=$('mwL'),bgL=$('bgL'),ceL=$('ceL'),nzL=$('nzL');
[mwEl,bgEl,ceEl,nzEl].forEach(e=>e.addEventListener('input',render));

// ---------- svg helpers ----------
const SVG=(w,h,c)=>`<svg viewBox="0 0 ${w} ${h}" role="img">${c}</svg>`;
const tx=(x,y,t,o={})=>`<text x="${x}" y="${y}" font-size="${o.s||10}" fill="${o.f||'#5f6b7a'}"
  text-anchor="${o.a||'middle'}">${t}</text>`;
function bars(el,data,color,fmt,opts={}){
  const W=440,H=opts.h||175,L=38,B=opts.B||34,T=12;
  const max=Math.max(...data.map(d=>d[1]))*1.15||1, bw=(W-L-8)/data.length;
  let c=`<line x1="${L}" y1="${H-B}" x2="${W}" y2="${H-B}" stroke="#e2e8f0"/>`;
  data.forEach((d,i)=>{const h=(d[1]/max)*(H-B-T),x=L+i*bw,y=H-B-h;
    const col=typeof color==='function'?color(d,i):color;
    c+=`<rect x="${x+bw*.14}" y="${y}" width="${bw*.72}" height="${Math.max(h,0)}" fill="${col}" rx="2"/>`;
    if(opts.vals)c+=tx(x+bw/2,y-4,fmt?fmt(d[1]):d[1],{s:9});
    c+=tx(x+bw/2,H-B+13,d[0],{s:opts.ls||9});});
  c+=tx(L-6,T+8,fmt?fmt(max):Math.round(max),{a:'end',s:9});
  el.innerHTML=SVG(W,H,c);
}
function lines(el,series,xs,opts={}){
  const W=460,H=opts.h||215,L=48,B=34,T=12,R=8;
  const xv=xs.map(Number),xmin=Math.min(...xv),xmax=Math.max(...xv);
  const all=series.flatMap(s=>s.pts.map(p=>p[1]));
  const ymax=Math.max(...all)*1.1,ymin=Math.min(0,...all);
  const X=v=>L+((v-xmin)/((xmax-xmin)||1))*(W-L-R);
  const Y=v=>H-B-((v-ymin)/((ymax-ymin)||1))*(H-B-T);
  let c=`<line x1="${L}" y1="${H-B}" x2="${W-R}" y2="${H-B}" stroke="#e2e8f0"/>`;
  [0,.25,.5,.75,1].forEach(f=>{const v=ymin+f*(ymax-ymin);
    c+=`<line x1="${L}" y1="${Y(v)}" x2="${W-R}" y2="${Y(v)}" stroke="#eef2f6"/>`;
    c+=tx(L-6,Y(v)+3,opts.yf?opts.yf(v):Math.round(v),{a:'end',s:9});});
  series.forEach(s=>{
    c+=`<path d="${s.pts.map((p,i)=>`${i?'L':'M'}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join('')}"
      fill="none" stroke="${s.col}" stroke-width="2" stroke-linejoin="round"/>`;
    s.pts.forEach(p=>c+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="2.6" fill="${s.col}"/>`);});
  xv.forEach(v=>c+=tx(X(v),H-B+14,opts.xf?opts.xf(v):v,{s:9}));
  if(opts.xlab)c+=tx((L+W-R)/2,H-3,opts.xlab,{s:10});
  if(opts.mark!==undefined){const x=X(opts.mark);
    c+=`<line x1="${x}" y1="${T}" x2="${x}" y2="${H-B}" stroke="#14202b" stroke-dasharray="3 3"/>`;}
  el.innerHTML=SVG(W,H,c);
}

// ---------- charts ----------
(function(){ // validation
  const W=460,H=150,L=40,B=30,T=14;
  const n=D.val.length, bw=(W-L-10)/n;
  let c='';
  D.val.forEach((r,i)=>{
    const max=Math.max(...D.val.map(v=>v.n_official))*1.2;
    const hT=(r.n_official/max)*(H-B-T), hM=(r.order_match/max)*(H-B-T);
    const x=L+i*bw;
    c+=`<rect x="${x+bw*.12}" y="${H-B-hT}" width="${bw*.34}" height="${hT}" fill="#e2e8f0" rx="2"/>`;
    c+=`<rect x="${x+bw*.5}" y="${H-B-hM}" width="${bw*.34}" height="${hM}" fill="var(--green)" rx="2"/>`;
    c+=tx(x+bw*.67,H-B-hM-5,`${r.order_match}/${r.n_official}`,{s:9,f:'#14202b'});
    c+=tx(x+bw/2,H-B+14,r.base_period,{s:9});});
  c+=`<line x1="${L}" y1="${H-B}" x2="${W}" y2="${H-B}" stroke="#e2e8f0"/>`;
  c+=tx(L,T,'IESO published (grey) vs reproduced exactly (green)',{s:9,a:'start'});
  document.getElementById('valChart').innerHTML=SVG(W,H,c);
})();

bars(document.getElementById('marginChart'),
  D.margins.map(m=>[m.base_period.slice(2,5),m.margin_5_6_mw]),
  'var(--accent)', v=>Math.round(v)+' MW', {ls:7.5,h:185,B:38});
const HR=[12,13,14,15,16,17,18,19,20,21];
bars(document.getElementById('hourChart'),
  HR.map(h=>[h,D.hours[h]||0]),
  d=>d[0]>=15&&d[0]<=20?'var(--accent)':'#cbd5e1', v=>v, {vals:true,h:185,B:38});
const MN=['J','F','M','A','M','J','J','A','S','O','N','D'];
bars(document.getElementById('monthChart'),
  MN.map((m,i)=>[m,D.months[i+1]||0]),
  d=>d[1]?'var(--blue)':'#e2e8f0', v=>v, {vals:true,h:150});
(function(){
  const f=D.fuel.filter(r=>r.peak_mw>50);
  const W=440,H=190,L=56,B=30,T=12;
  const max=Math.max(...f.map(r=>r.peak_mw))*1.1, bh=(H-B-T)/f.length;
  let c='';
  f.forEach((r,i)=>{
    const y=T+i*bh;
    c+=`<rect x="${L}" y="${y+bh*.12}" width="${(r.summer_mw/max)*(W-L-40)}" height="${bh*.33}" fill="#cbd5e1" rx="2"/>`;
    c+=`<rect x="${L}" y="${y+bh*.5}" width="${(r.peak_mw/max)*(W-L-40)}" height="${bh*.33}" fill="var(--accent)" rx="2"/>`;
    c+=tx(L-6,y+bh*.55,r.fuel,{a:'end',s:10,f:'#14202b'});});
  c+=tx(L,H-8,'summer average (grey) vs top-five hours (red), MW',{s:9,a:'start'});
  document.getElementById('fuelChart').innerHTML=SVG(W,H,c);
})();
document.getElementById('emisNote').innerHTML =
  `Ontario's grid is low-carbon on average and emphatically not at the margin.
   Gas supplies <b>${(D.fuel.find(f=>f.fuel==='gas').peak_share*100).toFixed(0)}%</b>
   of generation during the top-five hours against
   <b>${(D.fuel.find(f=>f.fuel==='gas').summer_share*100).toFixed(0)}%</b> on an
   average summer hour. Regressing hourly gas output on demand gives
   <b>${D.emis.gas_mw_per_demand_mw.toFixed(3)} MW of gas per MW of demand</b>
   (R²=${D.emis.r2.toFixed(2)}), so curtailment avoids
   <b>${D.emis.t_co2_per_mwh_curtailed.toFixed(3)} t CO₂e per MWh</b> &mdash; far
   more than a grid-average intensity would suggest.`;

function drawFrontier(){
  lines(document.getElementById('frontier'),
    POL.map(([k,,col])=>({col,pts:D.grid.filter(g=>g.policy===k)
      .sort((a,b)=>a.calls-b.calls).map(g=>[g.calls,g.peaks])})),
    [0,2,4,6,8,10,12],
    {xlab:'curtailment events called per year',yf:v=>v.toFixed(1),h:235});
}
lines(document.getElementById('sensChart'),
  POL.filter(p=>p[0]!=='oracle').map(([k,,col])=>({col,
    pts:NOISE.map(n=>{const r=D.sens3.find(s=>s.policy===k&&
      Math.abs(s.forecast_noise_c-n)<1e-9);return [n,r?r.net_cad:0];})})),
  NOISE,{xlab:'temperature forecast error injected, °C (MAE)',
    yf:v=>'$'+Math.round(v/1000)+'k',mark:1.5,h:235});

document.getElementById('ciRows').innerHTML = D.cmp
  .filter(r=>r.policy_a==='optimal_stopping')
  .map(r=>{const sig=r.p_value<0.05;
    return `<tr><td>${r.budget}</td>
    <td class="${sig?'sig':'nsig'}">${r.mean_diff>=0?'+':''}${F(r.mean_diff).replace('$','$')}</td>
    <td>[${F(r.ci_lo)}, ${F(r.ci_hi)}]</td>
    <td class="${sig?'sig':'nsig'}">${r.p_value.toFixed(3)}</td>
    <td>${r.n_wins}W&ndash;${r.n_losses}L&ndash;${r.n_base_periods-r.n_wins-r.n_losses}T</td></tr>`;}).join('');

document.getElementById('bpRows').innerHTML = D.margins.map(m=>{
  const b=D.perBp.find(p=>p.base_period===m.base_period)||{};
  const f=v=>v==null||Number.isNaN(v)?'&mdash;':(+v).toFixed(2);
  return `<tr><td>${m.base_period}</td>
    <td>${Math.round(m.peak_1_mw).toLocaleString()}</td>
    <td>${Math.round(m.peak_5_mw).toLocaleString()}</td>
    <td>${Math.round(m.margin_5_6_mw)} MW</td>
    <td>${m.days_within_500mw}</td>
    <td>${f(b.calendar)}</td><td><b>${f(b.optimal_stopping)}</b></td>
    <td>${f(b.oracle)}</td></tr>`;}).join('');

render();
</script></body></html>"""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    html = TEMPLATE.replace(
        "__DATA__", json.dumps(compact(), separators=(",", ":"), default=float)
    )
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
