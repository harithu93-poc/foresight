"""
Connector for SEC EDGAR's XBRL "company facts" API.

Docs: https://www.sec.gov/edgar/sec-api-documentation
Endpoint: https://data.sec.gov/api/xbrl/companyfacts/CIK{10-digit-padded}.json

This returns EVERY financial concept a company has ever tagged in its
filings (revenue, subscriber counts, etc.), going back years. We pull one
concept at a time and normalize it into a clean DataFrame.
"""

import requests
import pandas as pd

BASE_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

# SEC requires a real identifying User-Agent — replace with your own contact.
HEADERS = {"User-Agent": "Foresight POC research@example.com"}


def fetch_company_facts(cik: str) -> dict:
    """Pull the full XBRL facts blob for a company. cik is zero-padded to 10 digits."""
    padded_cik = str(cik).zfill(10)
    url = BASE_URL.format(cik=padded_cik)
    response = requests.get(url, headers=HEADERS, timeout=15)
    response.raise_for_status()
    return response.json()


def extract_concept_timeseries(facts: dict, concept: str, taxonomy: str = "us-gaap") -> pd.DataFrame:
    """
    Pull one tagged concept (e.g. 'Revenues') out of the raw facts blob and
    return it as a tidy DataFrame: start_date, end_date, value, form,
    fiscal_period, duration_days. Raises KeyError if this company never used
    this exact tag.

    Duration matters: 10-Qs report revenue TWICE — once for the standalone
    quarter ("3 months ended") and once for the year-to-date cumulative total
    ("6 months ended", "9 months ended") — both sharing the same end date.
    Without duration_days, those get silently mixed together.
    """
    units = facts["facts"][taxonomy][concept]["units"]
    # Most concepts report in USD; subscriber counts use "pure" or a custom unit.
    unit_key = next(iter(units))
    rows = units[unit_key]

    df = pd.DataFrame(rows)[["start", "end", "val", "form", "fp", "fy"]]
    df = df.rename(columns={
        "start": "start_date", "end": "end_date", "val": "value",
        "fp": "fiscal_period", "fy": "fiscal_year",
    })
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])
    df["duration_days"] = (df["end_date"] - df["start_date"]).dt.days
    return df.sort_values("end_date").reset_index(drop=True)


# Revenue tagging changed industry-wide around fiscal 2018-2019 when ASC 606
# (the new revenue recognition standard) took effect. Companies stopped using
# the old "Revenues" tag and switched to "RevenueFromContractWithCustomer...".
# A multi-year trend almost always needs BOTH tags stitched together.
REVENUE_CONCEPT_CANDIDATES = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]


def extract_revenue_timeseries(facts: dict, taxonomy: str = "us-gaap") -> pd.DataFrame:
    """Fetch every known revenue tag this company has ever used, merge into
    one continuous trend, and keep only clean single-quarter or single-year
    periods (dropping 6-month/9-month year-to-date duplicates)."""
    frames = []
    for concept in REVENUE_CONCEPT_CANDIDATES:
        try:
            frames.append(extract_concept_timeseries(facts, concept, taxonomy))
        except KeyError:
            continue  # this company simply never used this particular tag

    if not frames:
        raise ValueError("None of the known revenue concepts were found for this company.")

    combined = pd.concat(frames, ignore_index=True)

    is_single_quarter = combined["duration_days"].between(80, 100)
    is_single_year = combined["duration_days"].between(350, 380)
    combined = combined[is_single_quarter | is_single_year]

    combined = combined.sort_values("end_date").drop_duplicates(subset="end_date", keep="first")
    return combined.reset_index(drop=True)


def list_available_concepts(facts: dict, taxonomy: str = "us-gaap") -> list:
    """Debugging helper: every concept tag this company has ever used under a
    taxonomy. Handy for hunting down custom KPI tags (e.g. subscriber counts)."""
    return sorted(facts["facts"].get(taxonomy, {}).keys())


def list_taxonomies(facts: dict) -> list:
    """See which taxonomies are present — 'us-gaap' plus, sometimes, a
    company-specific extension namespace (e.g. a custom 'sfix' tag set)."""
    return list(facts["facts"].keys())
