.PHONY: up down logs test benchmark report clean

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api

test:
	pytest

benchmark:
	docker compose exec api python scripts/benchmark.py --base-url http://localhost:8000 --json-out results/benchmark.json

report:
	docker compose exec api python -m sdk metrics

clean:
	docker compose down -v
