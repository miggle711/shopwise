# Experiments

The scripts behind the numbers in the main README's "Experiment Results" section. They are one-off measurement scripts, not part of the app: they are excluded from mypy and relax a few lint rules (see `backend/ruff.toml`). Each one needs the stack from `docker-compose.yml` with `GOOGLE_API_KEY` and `JWT_SECRET_KEY` exported. Results vary run to run and the Gemini free tier can return 429s, so expect small differences from the published numbers.

Scripts that run inside the backend image expect this folder mounted at `/exp` and write to `/exp/out/` (create `out/` first):

```bash
docker compose up -d redis elasticsearch postgres
docker compose run --rm --no-deps backend sh -c "python scripts/seed_postgres.py && python scripts/seed_elasticsearch.py"
docker compose run --rm --no-deps -v "$PWD/backend/experiments:/exp" backend python /exp/<script>.py [arg]
```

| Script | Section | What it does |
|---|---|---|
| `retrieval_and_cache.py` | 2 and 3 | Argument `retrieval2` grades BM25, kNN, hybrid and reranked variants with a Gemini judge. `cache` checks the limit bug and paraphrase hits. `retrieval` is the older first pass |
| `intent_routing.py` | 4 | Runs the real classifier on order, cart, product and small-talk phrasings. The "before" numbers came from running it on the commit before #130 |
| `memory_extraction.py` | 5 | Does the real summariser save a stated preference, at 8 and 24 messages? Uses `memory_scenarios.py` |
| `memory_use.py` | 5 | Does a later chat use a saved preference? Runs on the host against the running backend (`COMPOSE_DIR` and `OUT` set) |
| `e2e_two_accounts.py` | 6 | 34 black-box checks of auth, cart, orders and the admin key against the running backend. Needs `COMPOSE_DIR`, `OUT`, `ADMIN_API_KEY`, `JWT_SECRET_KEY` |

Part 1 (golden dataset) is scored by `run_golden_experiment.py` and `run_golden_local.py` in `backend/`.
