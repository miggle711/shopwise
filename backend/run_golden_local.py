"""Score a locally served model on the golden dataset.

For checking tool selection and filters with no Gemini key and no Docker stack:
it sends each golden query to any OpenAI-compatible endpoint (vLLM, vllm-metal,
Ollama, ...) with the agent's real system prompt and tool schemas, and scores
the tool calls the model makes with golden_scoring.py, like
run_golden_experiment.py does for the real agent.

    vllm serve mlx-community/Qwen3-8B-4bit --port 8765 \\
        --enable-auto-tool-choice --tool-call-parser hermes
    python run_golden_local.py --model mlx-community/Qwen3-8B-4bit --limit 3
    python run_golden_local.py --model mlx-community/Qwen3-8B-4bit

A hosted OpenAI-compatible API works too. Keep the key in the environment or in backend/.env, pass
--enable-thinking so the Qwen-only chat_template_kwargs field isn't sent, and
--delay to stay under a free tier's request limit:

    GROQ_API_KEY=... python run_golden_local.py --model openai/gpt-oss-120b \\
        --url https://api.groq.com/openai/v1/chat/completions \\
        --api-key-env GROQ_API_KEY --enable-thinking --delay 3

What it does and doesn't measure:
  * The tools are not run, so Elasticsearch, Redis and Postgres are not needed.
  * list_categories is answered with the catalog's category names; a call to any
    other tool is recorded and ends the item. So this scores the model's choices,
    not the whole graph, and not what comes back from a search.
  * It is not a Gemini result. Numbers from different models aren't comparable.

Results are written to ``golden_local_results.json`` (override with --output).
"""
import argparse
import ast
import json
import os
import sys
import time
import urllib.error
import urllib.request

from golden_scoring import format_report, load_dataset, score_error, score_item, summarize

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BACKEND_DIR, "golden_dataset.json")
MAX_RATE_LIMIT_RETRIES = 5
MAX_RATE_LIMIT_WAIT = 120.0  # a longer Retry-After means a daily cap, not a per-minute one


class QuotaExhausted(Exception):
    """The API wants us back much later (a daily cap). Waiting request by request would only
    record every remaining item as a failure, so the run stops instead."""
DEFAULT_URL = "http://127.0.0.1:8765/v1/chat/completions"


def load_system_prompt() -> str:
    """The agent's system prompt, read from app/graph.py without importing it
    (importing it would start Langfuse and build a Gemini client)."""
    with open(os.path.join(BACKEND_DIR, "app", "graph.py")) as f:
        for node in ast.parse(f.read()).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "ECOMMERCE_SYSTEM_PROMPT":
                return ast.literal_eval(node.value)
    raise RuntimeError("ECOMMERCE_SYSTEM_PROMPT not found in app/graph.py")


def build_tools() -> list[dict]:
    """The tool schemas the agent's model is given."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from cart_tools import CART_TOOLS
    from order_tools import ORDER_TOOLS
    from tools import PRODUCT_TOOLS

    return [convert_to_openai_tool(t) for t in PRODUCT_TOOLS + CART_TOOLS + ORDER_TOOLS]


def categories_reply() -> str:
    """What list_categories returns, built from the names the query_products schema lists."""
    from tools import CATEGORY_NAMES

    return json.dumps({"categories": [{"name": n, "icon": ""} for n in CATEGORY_NAMES]})


def _error_message(error: urllib.error.HTTPError) -> str:
    """The API's own explanation of an error, or "" if there isn't a readable one."""
    try:
        body = error.read().decode("utf-8", "replace")
    except Exception:
        return ""
    try:
        return str(json.loads(body)["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return body.strip()[:300]


def http_post(url: str, timeout: float, api_key: str | None = None):
    # Hosted APIs behind Cloudflare (Groq) reject urllib's default user agent with a 403.
    headers = {"Content-Type": "application/json", "User-Agent": "shopwise-golden-runner/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def post(body: dict) -> dict:
        attempt = 0
        while True:
            attempt += 1
            request = urllib.request.Request(url, json.dumps(body).encode(), headers)
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return json.load(response)
            except urllib.error.HTTPError as e:
                if e.code != 429:
                    raise
                detail = _error_message(e)
                try:
                    retry_after = float(e.headers.get("Retry-After", ""))
                except ValueError:
                    retry_after = None
                if "per day" in detail.lower() or (retry_after is not None and retry_after > MAX_RATE_LIMIT_WAIT):
                    raise QuotaExhausted(detail or "429 Too Many Requests, retry-after " + str(retry_after)) from e
                if attempt > MAX_RATE_LIMIT_RETRIES:
                    raise
                wait = min(max(retry_after if retry_after is not None else 15.0, 1.0), MAX_RATE_LIMIT_WAIT)
                print(f"  rate limited, waiting {wait:.0f}s", file=sys.stderr, flush=True)
                time.sleep(wait)

    return post


def run_item(item, *, post, model, system_prompt, tools, category_reply, max_turns=3, thinking=False):
    """Run one golden item through the model and score the tool calls it made.

    ``post`` takes a request body and returns the endpoint's response, so tests
    can stand in for the model.
    """
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": item["input"]}]
    calls = []
    try:
        for _ in range(max_turns):
            body = {
                "model": model,
                "temperature": 0,
                "max_tokens": 300,
                "tools": tools,
                "tool_choice": "auto",
                "messages": messages,
            }
            if not thinking:
                body["chat_template_kwargs"] = {"enable_thinking": False}  # Qwen3; others ignore it
            message = post(body)["choices"][0]["message"]
            raw = message.get("tool_calls") or []
            turn = [
                {"tool": c["function"]["name"], "args": json.loads(c["function"]["arguments"] or "{}")} for c in raw
            ]
            calls += turn
            # Only list_categories is answered; anything else ends the item.
            if not raw or any(c["tool"] != "list_categories" for c in turn):
                break
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": raw})
            messages += [{"role": "tool", "tool_call_id": c["id"], "content": category_reply} for c in raw]
        return score_item(item, calls)
    except QuotaExhausted:
        raise
    except Exception as e:
        return score_error(item, f"{type(e).__name__}: {e}")


def resolve_api_key(name: str, env_file: str) -> str | None:
    """The key from the environment, else from ``env_file``. Never printed."""
    from dotenv import dotenv_values  # pydantic-settings already depends on it

    return os.environ.get(name) or (dotenv_values(env_file).get(name) if os.path.exists(env_file) else None)


def non_negative_int(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 or greater")
    return n


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or greater")
    return n


def non_negative_float(value):
    n = float(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 or greater")
    return n


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="model name the endpoint serves")
    parser.add_argument("--url", default=DEFAULT_URL, help="chat completions endpoint (default: %(default)s)")
    parser.add_argument("--dataset", default=DATASET_PATH, help="dataset JSON to score (default: %(default)s)")
    parser.add_argument(
        "--split", help="only items whose 'split' field equals this (e.g. dev or heldout); items with no split are skipped"
    )
    parser.add_argument("--limit", type=non_negative_int, default=None, help="only the first N items")
    parser.add_argument("--max-turns", type=positive_int, default=3, help="model calls per item (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=600, help="seconds per request (default: %(default)s)")
    parser.add_argument(
        "--api-key-env", metavar="NAME", help="variable holding a bearer token (hosted APIs), from the environment or --env-file"
    )
    parser.add_argument("--env-file", default=os.path.join(BACKEND_DIR, ".env"), help="read --api-key-env from here if unset (default: %(default)s)")
    parser.add_argument("--delay", type=non_negative_float, default=0, help="seconds to wait between items, for rate limits")
    parser.add_argument("--enable-thinking", action="store_true", help="leave Qwen3-style thinking on")
    parser.add_argument("--output", default=os.path.join(BACKEND_DIR, "golden_local_results.json"))
    return parser


def main():
    args = build_parser().parse_args()

    # Look the key up before the placeholders below: when it is GOOGLE_API_KEY, the placeholder
    # would be found first and sent as the bearer token (Google answers an invalid key with a 400).
    api_key = None
    if args.api_key_env:
        api_key = resolve_api_key(args.api_key_env, args.env_file)
        if not api_key:
            sys.exit(f"{args.api_key_env} is not set in the environment or in {args.env_file}")

    # app.config needs these when tools are imported; with no --api-key-env this script never calls Gemini.
    os.environ.setdefault("GOOGLE_API_KEY", "unused-by-the-local-runner")
    os.environ.setdefault("JWT_SECRET_KEY", "unused-by-the-local-runner")

    items = load_dataset(args.dataset)
    if args.split:
        items = [i for i in items if i.get("split") == args.split]
        if not items:
            sys.exit(f"no items with split={args.split!r} in {args.dataset}")
    if args.limit is not None:
        items = items[: args.limit]
    context = {
        "post": http_post(args.url, args.timeout, api_key),
        "model": args.model,
        "system_prompt": load_system_prompt(),
        "tools": build_tools(),
        "category_reply": categories_reply(),
        "max_turns": args.max_turns,
        "thinking": args.enable_thinking,
    }

    scores = []
    for i, item in enumerate(items):
        if i and args.delay:
            time.sleep(args.delay)
        started = time.time()
        try:
            score = run_item(item, **context)
        except QuotaExhausted as e:
            sys.exit(
                f"stopped before {item['id']} ({len(scores)} of {len(items)} scored): {e}\n"
                "Nothing was written: a partial run would read as a score."
            )
        scores.append(score)
        print(
            f"{item['id']} {time.time() - started:5.1f}s tool={score['tool_correct']} "
            f"filters={score['filters_correct']} called={score['called_tools']}",
            file=sys.stderr,
            flush=True,
        )

    summary = summarize(scores)
    print("\n" + format_report(scores, summary))
    with open(args.output, "w") as f:
        json.dump({"model": args.model, "summary": summary, "scores": scores}, f, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
