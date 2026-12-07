# ABC Credit Loan Chatbot

An academic vehicle-loan application prototype. With the adaptive model
(`hgb-adaptive-v3`, used automatically when present) the chatbot picks each
question from the earlier answers and stops once the decision is settled:
about 3.7 short questions on average instead of 8 (the vehicle is one list
grouped by type). Without it, the chatbot asks
eight questions that branch on earlier answers (vehicle type narrows the model
list; the active-loan answer picks the last question) and calls the packaged
CatBoost model (`catboost-minimal-v3`). The browser only
collects answers and presents the backend decision; it does not make credit
decisions. The chatbot never collects names, phone numbers, PAN or documents.

## Start locally

For a quick API-only run, install the backend and start it from the repository
root:

```powershell
uv sync --project backend --extra dev
uv run --project backend alembic -c backend/alembic.ini upgrade head
uv run --project backend uvicorn abc_credit.api.main:app --app-dir backend/src --reload
```

Serve `frontend/` over HTTP (for example,
`python -m http.server 5173 --directory frontend`) and open
`http://localhost:5173`. The frontend defaults to the same
origin `/api/v1`; for separate local servers set the API base URL to
`http://localhost:8000/api/v1` in `frontend/index.html`.

For a one-command Docker setup with PostgreSQL, migration, backend, and frontend,
see [deployment instructions](docs/deployment.md) and run `docker compose up --build`.
Provide the private model artifacts locally under `models/` before starting the
stack. They are ignored by Git and must be transferred privately.

## Model and data

The model uses age (18–60), pincode, vehicle, vehicle price, loan amount, and
active-loan status. Vehicle price is used to derive LTV. The private handoff
contains the model and reference tables; use `smoke_test_model.py` to check the
local installation. Do not commit model artifacts or raw applicant data.

The short project report (fields kept, data issues, model choice, metrics,
latency, and the chosen X and Y) is [`reports/final_report.md`](reports/final_report.md).
The exploratory data-quality findings are in
[`reports/phase_a_findings.md`](reports/phase_a_findings.md). The modelling
pipeline and API contracts are documented under `docs/`.

## Dynamic questions (adaptive model)

`hgb-adaptive-v3` scores partial applications, so the chatbot asks the scored
questions in an order chosen from earlier answers and stops once the remaining
answers are unlikely to change the decision. The vehicle is one screen (models
grouped by type); the unscored follow-ups are skipped unless
`ABC_SANCTION_FOLLOW_UPS=on` (see
[conversation flow](docs/conversation/conversation_flow.md#dynamic-question-order-adaptive-model)).
Train and package it from the repository root with the private training file at
`data/raw/training_data.csv`, on all labelled records like `catboost-minimal-v3`:

```powershell
uv run --project backend python -m abc_credit.modeling.package_catboost_adaptive_v3 --all-data
# without CatBoost: add --classifier hgb  (writes models/hgb_adaptive_v3)
```

The backend uses an adaptive artifact automatically when one is present under
`models/` (unless `ABC_MODEL_PATH` says otherwise); `ABC_ADAPTIVE_QUESTIONS=off`
restores the fixed branching flow. Expected unseen performance (nested 5-fold
cross-validation, 5,000 simulated applicants): 3.73 questions on average
instead of 8 (2–6 per applicant), 99.0% of decisions identical to asking all
six, accuracy 86.1% (86.0% with six answers), DECLINED recall 39.0% (42.3% with
six answers on the same applicants). See
`reports/modeling/hgb_adaptive_v3_report.md`. Without the artifact,
`ABC_MODEL_PROVIDER=mock-adaptive` demos the flow.

## Repository layout

- `backend/`: FastAPI application, migrations, and Python package
- `frontend/`: browser client and English/Hindi prompts
- `docs/`: contracts, conversation flow, and deployment guide
- `reports/`: data-quality and modelling reports
- `models/`: private, local model artifacts (Git ignored)

## Development checks

```powershell
uv sync --project backend --extra dev
uv run --project backend pytest backend/tests
uv run --project backend ruff check backend
```

GitHub Actions runs the Python test and lint checks on pushes and pull requests.
