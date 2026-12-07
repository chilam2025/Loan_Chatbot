# Local deployment

This Compose setup runs PostgreSQL, applies Alembic migrations, starts the API,
and serves the browser client through Nginx. Nginx proxies `/api/` to the API.

1. Install Docker Compose and copy `.env.example` to `.env`. Change the local
   PostgreSQL password in both `POSTGRES_PASSWORD` and the password portion of
   `ABC_DATABASE_URL`. Set `GEMINI_API_KEY` in `.env` (a free key from Google
   AI Studio) to enable generative answers from Saarthi, the customer
   assistant. `GEMINI_MODEL` defaults to `gemini-3.5-flash`. `OPENAI_API_KEY`
   and `OPENAI_MODEL` are an optional backup provider. Without any key,
   Saarthi uses its built-in FAQ. Keys are used by the backend only; a local
   `uvicorn` run also reads these four values from `.env`. Do not commit
   `.env` or put a key in frontend code.
2. Unzip the private handoff `abc_credit_model.zip` into `models/`, so these
   files exist: `models/hgb_adaptive_v3/decision_model.joblib`,
   `models/hgb_adaptive_v3/metadata.json`, and
   `models/reference/reference_tables.json`. These files are ignored by Git.
3. From the repository root, run `docker compose up --build`.
4. Open `http://localhost:8080`. Check `http://localhost:8080/ready` for model
   and reference-table readiness. Stop with `docker compose down`.

Compose waits for PostgreSQL, runs migrations once, and starts the API only after
migration succeeds. Decision requests return 503 if the private model or tables
are unavailable. For local Python development, install with
`uv sync --project backend --extra dev`, run migrations with
`uv run --project backend alembic -c backend/alembic.ini upgrade head`, and
start the API with
`uv run --project backend uvicorn abc_credit.api.main:app --app-dir backend/src --reload`.

The mock model is intended for automated tests and demos only. Set
`ABC_MODEL_PROVIDER=mock` only when deliberately running without the trained
artifact; it does not make the vehicle catalogue available without reference
tables.
