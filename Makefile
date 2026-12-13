export PYTHONPATH := src
-include .env
export

.PHONY: db ingest serve eval sweep retrieval test lint all

db:        ; docker compose up -d db
ingest:    ; python -m support_agent.ingest && python -c "from support_agent.tools import seed_orders; seed_orders()"
serve:     ; uvicorn support_agent.api:app --host 0.0.0.0 --port 8000
eval:      ; python evals/run_evals.py --tag latest --min-answer-acc 0.60 --min-routing-acc 0.90
sweep:     ; python evals/run_evals.py --sweep
retrieval: ; python evals/run_evals.py --compare-retrieval
test:      ; pytest -q
lint:      ; ruff check src tests evals
all: ingest retrieval sweep eval
