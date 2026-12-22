"""The second reason to curtail: what a peak hour is made of.

Ontario's grid is low-carbon on average and emphatically not low-carbon at the
margin. Nuclear and hydro run flat; the last megawatt on a July afternoon comes
from a gas plant. So an hour of curtailment avoids far more carbon than the
annual average intensity suggests, and the avoided tonnage is worth stating
alongside the dollars for any site carrying a reduction target.

Method
------
The marginal emissions factor is estimated by regressing hourly gas output on
hourly Ontario demand within the cooling season. The slope is the megawatts of
gas that appear per megawatt of demand — the share of a marginal megawatt that
gas actually serves — and multiplying by a gas emissions intensity converts it
to carbon. This is the standard approach for a marginal factor and it is far
more honest than applying a grid-average intensity, which would understate the
effect several-fold.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from . import config as C

#: Emissions intensity of Ontario gas-fired generation, tonnes CO2e per MWh.
#: Ontario's fleet mixes combined-cycle plants with simple-cycle peakers; 0.45
#: is a mid-range figure for the combined fleet. Exposed here so a reader can
#: substitute their own and see the result move.
GAS_INTENSITY_T_PER_MWH = 0.45

FUEL_NS = "{http://www.ieso.ca/schema}"


def load_fuel_mix() -> pd.DataFrame:
    """Hourly generator output by fuel type, EST."""
    rows: list[tuple] = []
    for path in sorted(C.RAW_IESO.glob("fuelmix_*.xml")):
        try:
            tree = ET.parse(path)
        except ET.ParseError:
            continue
        root = tree.getroot()
        for day in root.iter(f"{FUEL_NS}DailyData"):
            d = day.findtext(f"{FUEL_NS}Day")
            if not d:
                continue
            for hr in day.iter(f"{FUEL_NS}HourlyData"):
                h = hr.findtext(f"{FUEL_NS}Hour")
                if not h:
                    continue
                for ft in hr.iter(f"{FUEL_NS}FuelTotal"):
                    fuel = ft.findtext(f"{FUEL_NS}Fuel")
                    out = ft.findtext(f".//{FUEL_NS}Output")
                    if fuel is None or out is None or out == "":
                        continue
                    rows.append((d, int(h), fuel.strip().upper(), float(out)))
    if not rows:
        return pd.DataFrame(columns=["ts", "fuel", "output_mw"])
    df = pd.DataFrame(rows, columns=["date", "hour", "fuel", "output_mw"])
    df["ts"] = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"] - 1, unit="h")
    wide = (
        df.pivot_table(index="ts", columns="fuel", values="output_mw",
                       aggfunc="sum")
        .sort_index()
    )
    wide.columns = [c.lower() for c in wide.columns]
    return wide.reset_index()


def marginal_factor(
    hourly: pd.DataFrame, fuel: pd.DataFrame, months: tuple[int, ...] = (6, 7, 8, 9)
) -> dict:
    """Estimate tonnes of CO2e avoided per MWh curtailed at the margin."""
    if fuel.empty or "gas" not in fuel.columns:
        return {}
    m = hourly.merge(fuel[["ts", "gas"]], on="ts", how="inner").dropna(
        subset=["gas", "peak_series_mw"]
    )
    m = m[m["ts"].dt.month.isin(months)]
    if len(m) < 1000:
        return {}
    x = m["peak_series_mw"].to_numpy(dtype=float)
    y = m["gas"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    r2 = 1.0 - resid.var() / y.var()
    return {
        "gas_mw_per_demand_mw": float(slope),
        "r2": float(r2),
        "n_hours": int(len(m)),
        "t_co2_per_mwh_curtailed": float(slope * GAS_INTENSITY_T_PER_MWH),
        "gas_intensity_assumed": GAS_INTENSITY_T_PER_MWH,
    }


def peak_hour_fuel_mix(hourly: pd.DataFrame, fuel: pd.DataFrame) -> pd.DataFrame:
    """Fuel mix during the top-five hours, against the summer average."""
    from .truth import top_hours

    if fuel.empty:
        return pd.DataFrame()
    th = top_hours(hourly)
    cols = [c for c in fuel.columns if c != "ts"]
    f = fuel.set_index("ts")
    peak = f.reindex(pd.DatetimeIndex(th["ts"])).dropna(how="all")
    summer = f[f.index.month.isin([6, 7, 8, 9])]
    if peak.empty or summer.empty:
        return pd.DataFrame()
    out = pd.DataFrame(
        {
            "fuel": cols,
            "peak_mw": [peak[c].mean() for c in cols],
            "summer_mw": [summer[c].mean() for c in cols],
        }
    )
    out["peak_share"] = out["peak_mw"] / out["peak_mw"].sum()
    out["summer_share"] = out["summer_mw"] / out["summer_mw"].sum()
    out["extra_mw_at_peak"] = out["peak_mw"] - out["summer_mw"]
    return out.sort_values("peak_mw", ascending=False).reset_index(drop=True)


def main() -> None:
    hourly = pd.read_parquet(C.PROCESSED / "hourly.parquet")
    fuel = load_fuel_mix()
    if fuel.empty:
        print("no fuel-mix data; run peakhunter.download first")
        return
    fuel.to_parquet(C.PROCESSED / "fuel_mix.parquet", index=False)
    print(f"fuel mix: {len(fuel):,} hours "
          f"{fuel['ts'].min():%Y-%m-%d} -> {fuel['ts'].max():%Y-%m-%d}")

    mix = peak_hour_fuel_mix(hourly, fuel)
    mix.to_csv(C.PROCESSED / "peak_fuel_mix.csv", index=False)
    print("\nfuel mix at the top-five hours vs the summer average:")
    print(mix.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    mf = marginal_factor(hourly, fuel)
    if mf:
        pd.DataFrame([mf]).to_csv(C.PROCESSED / "marginal_emissions.csv", index=False)
        print(f"\nmarginal gas response: {mf['gas_mw_per_demand_mw']:.3f} MW gas "
              f"per MW demand (R2={mf['r2']:.2f}, n={mf['n_hours']:,})")
        print(f"marginal intensity   : "
              f"{mf['t_co2_per_mwh_curtailed']:.3f} t CO2e per MWh curtailed")
        for mw, hrs in ((5, 5), (10, 5)):
            t = mf["t_co2_per_mwh_curtailed"] * mw * hrs
            print(f"  {mw} MW curtailed for {hrs} h: {t:,.1f} t CO2e per event")


if __name__ == "__main__":
    main()
