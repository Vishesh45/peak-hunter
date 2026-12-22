"""Configuration: paths, data sources, station metadata and cost assumptions.

Every constant that a reader might want to challenge lives here, so the
analysis can be re-run under different assumptions without editing logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
RAW_IESO = RAW / "ieso"
RAW_WEATHER = RAW / "weather"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

for _p in (RAW_IESO, RAW_WEATHER, PROCESSED, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Study window
# --------------------------------------------------------------------------
# The Industrial Conservation Initiative opened to Class A customers in 2011.
# IESO base periods run 1 May -> 30 April.
FIRST_YEAR = 2003
LAST_YEAR = 2026

# --------------------------------------------------------------------------
# IESO public report endpoints
# --------------------------------------------------------------------------
# reports-public.ieso.ca serves the public market reports without a session.
IESO_DEMAND_URL = (
    "https://reports-public.ieso.ca/public/Demand/PUB_Demand_{year}.csv"
)
IESO_HOEP_URL = (
    "https://reports-public.ieso.ca/public/PriceHOEPPredispOR/"
    "PUB_PriceHOEPPredispOR_{year}.csv"
)
# IESO's own ICI Ontario Demand series: the authoritative basis for peak
# determination. Published from the 2022-23 base period onward. Earlier base
# periods fall back to the Hourly Demand Report.
IESO_ICIDEMAND_URL = (
    "https://reports-public.ieso.ca/public/ICIDemand/PUB_ICIDemand_{year}.csv"
)
ICIDEMAND_FIRST_YEAR = 2022

# Generator output by fuel type, for the emissions co-benefit.
IESO_FUELMIX_URL = (
    "https://reports-public.ieso.ca/public/GenOutputbyFuelHourly/"
    "PUB_GenOutputbyFuelHourly_{year}.xml"
)

IESO_GA_WORKBOOKS = {
    "ga_values_mwh.xlsx": "https://www.ieso.ca/-/media/Files/IESO/Power-Data/"
    "data-directory/Global-Adjustment-Values-MWh.xlsx",
    "ga_cost_by_class.xlsx": "https://www.ieso.ca/-/media/Files/IESO/Power-Data/"
    "data-directory/Global-Adjustment-Components-Costs-Consumption-by-Class.xlsx",
}

# --------------------------------------------------------------------------
# Environment and Climate Change Canada hourly climate data
# --------------------------------------------------------------------------
ECCC_URL = (
    "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
    "?format=csv&stationID={station}&Year={year}&Month={month}&Day=1"
    "&timeframe=1&submit=Download+Data"
)


@dataclass(frozen=True)
class Station:
    """An ECCC hourly climate station standing in for a population centre.

    ECCC retires and re-issues station IDs, so each centre carries a list of
    candidate IDs tried newest-first. ``weight`` is the 2021 Census CMA
    population in millions, used to build a population-weighted provincial
    temperature.
    """

    name: str
    candidates: tuple[int, ...]
    weight: float


# Candidate IDs, newest first, cover the whole 2003-2026 window. Each one was
# checked against ECCC's Station Inventory (Station ID, Climate ID, first and
# last year of hourly data) and every ID for a centre sits at the same airport.
# Earlier versions listed IDs for the wrong station (Ottawa CDA and Ramore TS
# have no hourly data) and missed two re-issued IDs, which left Ottawa,
# Waterloo, Sudbury and Windsor silent for years: tests/test_timebase.py now
# checks station coverage year by year.
STATIONS: tuple[Station, ...] = (
    Station("Toronto", (51459, 5097, 31688), 6.20),   # Intl A 2013-, Pearson -2013
    Station("Ottawa", (49568, 4337), 1.07),           # Intl A 2011-, Macdonald-Cartier -2011
    Station("Hamilton", (49908, 4932), 0.79),         # Hamilton A 2011-, Hamilton A -2011
    Station("Waterloo", (48569, 32008), 0.58),        # Kitchener/Waterloo 2010-, Region of Waterloo Intl 2002-2010
    Station("London", (50093, 4789), 0.54),           # London A 2012-, London Intl -2012
    Station("Windsor", (54738, 52838, 4716), 0.42),   # Windsor A: 2018-, 2014-2018, -2014
    Station("Sudbury", (50840, 4132), 0.17),          # Sudbury A 2013-, Sudbury A -2013
)

# --------------------------------------------------------------------------
# Cost model (defaults; every figure is a named, overridable assumption)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CostModel:
    """Economics of a single Class A participant.

    A Class A customer's Peak Demand Factor (PDF) is its average hourly
    demand across the five base-period peak hours divided by Ontario's
    average hourly demand across the same five hours. Its annual Global
    Adjustment charge is PDF multiplied by the Class A GA pool.

    Reducing load by ``curtailable_mw`` during a captured peak hour lowers the
    numerator of the PDF by ``curtailable_mw / 5`` MW-hours of average demand.
    """

    curtailable_mw: float = 5.0
    """Load the site can shed during a called event, in MW."""

    baseline_mw: float = 12.0
    """Average site demand during a peak hour with no curtailment, in MW."""

    class_a_ga_pool_musd: float = 1_600.0
    """Annual Class A Global Adjustment pool, in millions of dollars.
    Overridden at runtime by the figure parsed from the IESO workbook."""

    cost_per_event: float = 12_000.0
    """Production cost of one called curtailment event (lost output,
    overtime, restart losses)."""

    def ga_saving_per_peak_captured(self, peak_hours_ontario_mw: float) -> float:
        """Dollars saved per peak hour successfully curtailed.

        Each of the five peak hours carries one fifth of the PDF, so shaving
        ``curtailable_mw`` off one captured hour removes
        ``curtailable_mw / 5 / mean_ontario_peak_mw`` from the PDF.
        """
        pdf_delta = (self.curtailable_mw / 5.0) / peak_hours_ontario_mw
        return pdf_delta * self.class_a_ga_pool_musd * 1e6


DEFAULT_COSTS = CostModel()

# Hours of the day a site would realistically curtail (hour-ending, EST).
CURTAILMENT_WINDOW = (15, 16, 17, 18, 19, 20)
