"""
Data Collection agent.

Every LangGraph node has the same shape: (state: dict) -> dict of updates.
This one tries the real SEC EDGAR API first; if that's unreachable (e.g. a
sandboxed environment with no internet to data.sec.gov), it falls back to a
local fixture so the rest of the pipeline can still be exercised end to end.
"""

import json
import os
import pandas as pd
from src.connectors.sec_edgar import fetch_company_facts, extract_revenue_timeseries
from src.utils import df_to_records

FIXTURE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "fixtures")

# Maps a company name to (concept name in SEC's taxonomy, fixture filename)
# NOTE: consumer subscriber counts aren't standardized us-gaap tags like
# "Revenues" — companies often custom-tag them, which is why real pipelines
# need this kind of per-company mapping.
COMPANY_CONFIG = {
    "Stitch Fix": {
        "cik": "1576942",
        "fixture": "stitch_fix_active_clients.json",
    },
}


def data_collection_agent(state: dict) -> dict:
    company = state["company_name"]
    config = COMPANY_CONFIG[company]

    try:
        facts = fetch_company_facts(config["cik"])
        df = extract_revenue_timeseries(facts)
        print(f"[data_collection] Live SEC EDGAR pull succeeded for {company} ({len(df)} periods)")
    except Exception as e:
        print(f"[data_collection] Live pull failed ({e.__class__.__name__}: {e}) "
              f"-> falling back to fixture for {company}")
        fixture_path = os.path.join(FIXTURE_DIR, config["fixture"])
        with open(fixture_path) as f:
            rows = json.load(f)
        df = pd.DataFrame(rows)
        df["end_date"] = pd.to_datetime(df["end_date"])
        # Fixture has no start_date, so approximate duration_days by form —
        # good enough to exercise downstream agents that expect this column.
        df["duration_days"] = df["form"].map({"10-K": 365, "10-Q": 90}).fillna(90)

    # The quality gate mentioned back in the architecture diagram lives here:
    # downstream agents should not run on too little data to be meaningful.
    data_quality_ok = len(df) >= 4

    return {
        "raw_financials": df_to_records(df),
        "data_quality_ok": data_quality_ok,
    }
