# Foresight — Multi-Agent Churn & Revenue Trend Intelligence (POC)

## What's built so far
- `src/state.py` — shared state schema every agent reads/writes
- `src/connectors/sec_edgar.py` — real SEC EDGAR XBRL API client
- `src/agents/data_collection.py` — Data Collection agent (live API + fixture fallback)
- `src/graph.py` — LangGraph wiring with a working conditional data-quality gate
- `run_poc.py` — entry point

## Setup
```bash
pip install -r requirements.txt
```

Edit `src/connectors/sec_edgar.py` and replace the `User-Agent` in `HEADERS`
with your own name + email — SEC EDGAR rejects requests without one.

## Run
```bash
python run_poc.py
```

On a machine with normal internet access, this pulls live data from SEC
EDGAR. In network-restricted sandboxes it falls back to the fixture in
`data/fixtures/`, and prints which path it took.

## Next steps (not yet built)
1. **Churn prediction agent** — scikit-learn/XGBoost model + SHAP, added as
   a new node after `data_collection`
2. **Market trend agent** — Claude + web search for external signal
3. **Insight synthesis agent** — Claude reasoning node combining the two
4. **Human review checkpoint** — LangGraph `interrupt()` before roadmap output
5. **Roadmap & reporting agent** — final Claude-generated recommendations

Each one follows the exact same pattern used here: a function that takes
`state`, does its job, and returns a dict of updates.
