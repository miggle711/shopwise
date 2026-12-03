# Contributing

Shopwise is a shopping assistant: an Angular frontend, a FastAPI backend, and a LangGraph agent that searches a product catalog in Elasticsearch. See `README.md` for the architecture and `docs/decisions.md` for why it is built this way.

## Setup

The whole stack runs with Docker Compose. Follow `DOCKER_SETUP.md` for the details, including one gotcha that catches everyone: `docker compose up` reads your shell environment, not `backend/.env`, so export the values first.

```
cp backend/.env.example backend/.env     # set GOOGLE_API_KEY and JWT_SECRET_KEY
docker compose up --build
docker compose exec backend python scripts/seed_postgres.py
docker compose exec backend python scripts/seed_elasticsearch.py
```

Seed Postgres before Elasticsearch, because the Elasticsearch seed reads from Postgres.

Frontend, if you are working on it outside Docker:

```
cd frontend/chatbot-ui
npm install
npm start
```

## Tests

Backend tests use pytest, with Elasticsearch, Redis and the embedding model mocked out, so no services are needed:

```
cd backend
pip install -r requirements.txt
pytest -m "not llm"
```

`JWT_SECRET_KEY` must be set (any value) or the app config fails to load. CI sets a dummy one. Tests marked `llm` call a real model and need a real `GOOGLE_API_KEY`, so CI skips them.

Lint the backend with [ruff](https://docs.astral.sh/ruff/), using the rules in `backend/ruff.toml` (correctness checks only, not style):

```
pip install ruff==0.17.6
ruff check backend
```

Type-check it with mypy, using `backend/mypy.ini`. It is lenient: the models use SQLAlchemy's older `Column` style, so a few checks are off in the modules that handle ORM rows. Run it from `backend` with the dependencies installed:

```
pip install mypy==1.13.0
cd backend && mypy .
```

Frontend, from `frontend/chatbot-ui`. Install with `--legacy-peer-deps`, like the Dockerfiles do:

```
npm ci --legacy-peer-deps
npm run build
npx ng test --watch=false
```

Use Node 22, as the Dockerfiles do (`frontend/chatbot-ui/.nvmrc` says so). On newer Node versions several tests fail because `localStorage` is missing from the test environment.

## Branches and commits

- Branch from a fresh `main`.
- Name the branch with a prefix that says what it is: `fix/`, `feat/`, `docs/`, `chore/`, `refactor/` or `test/`.
- Start the commit title with the same prefix: `fix: ...`, `feat: ...`.
- Keep commits one line, a short declarative sentence. Reasoning, detail, and evidence belong in the PR description, not the commit message.
- Keep one concern per PR.

## Comments

Comment the why, never the what. Code already says what it does; a comment restating that is noise, so delete it if nothing is lost without it. Write one only for something a reader couldn't infer unaided: a hidden constraint, a workaround for a specific real bug, a decision that looks wrong until you know the reason. The note in `cart_tools.py` explaining why `view_cart` infers its schema instead of declaring an empty one is the kind of comment to write.

No changelog-in-comments: an issue number or "added for X" dates the comment and rots as the code changes. The PR description and git history are where that belongs. No commented-out code. If a comment needs a paragraph, the logic probably needs restructuring instead.

## Pull requests

Link the issue in the first line (`Fixes #N`, or `Part of #N` if the PR doesn't complete it).

The description should show the change on real data, not just describe it:

1. **Problem:** the real failure, with the actual error output, log excerpt or Langfuse trace, not a paraphrase.
2. **Fix:** what changed and why this is the right layer to fix it at.
3. **After:** the same scenario with the new behaviour, from a real run where you can, not a hypothetical.
4. **Tests:** what is covered and the suite result.

CI runs on every PR and push to `main`. `.github/workflows/backend-tests.yml` runs the backend tests, and `.github/workflows/ci.yml` runs ruff and mypy on the backend (mypy is lenient on purpose, see `backend/mypy.ini`), tests the MCP server (which has its own requirements file), and tests and builds the frontend. The backend tests mock out Elasticsearch, Redis and the model, so passing them does not prove that search or agent behaviour still works.

Before merging a change to search, prompts, the graph, or tools:

- Run it against the real stack, not just the mocked tests.
- Run the golden dataset (`backend/run_golden_experiment.py`) and paste the before and after accuracy. If the change could affect reported numbers, say so explicitly.
- Never paste API keys, JWTs or `.env` contents into a PR, issue, or trace link.

### Numbers behind a claim

Every number or "I checked that" in a PR description should be reproducible by someone else. Say what you ran (the real command and the data it ran on), not just the result. If it needs a seeded catalog, say which seed.

### Tests

Write a test because a real code path matters, not to raise a coverage number. One test per real behaviour; parametrize variants of the same behaviour instead of copy-pasting a near-identical test. Skip a test that only restates the code.

A path is worth a test when it is something the app really exercises, something a real incident has already hit, or logic that is cheap to check without a live model but currently only gets caught by an expensive real failure. A regression test must fail without the fix, so check this by stashing the source change and running the test.

### Stacked PRs

When a PR depends on another that's still open:

- Base it on the other PR's branch, so the diff shows only its own change.
- Say so in the description, and the merge order.
- After the base PR merges, retarget and rebase.

## Issues

Give a real repro: the request or prompt, the actual error or log output, and the trace id if there is one. "This doesn't work" without a real example makes it much harder for anyone else to pick up. For retrieval problems, include the query and what came back.
