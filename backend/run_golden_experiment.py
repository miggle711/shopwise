"""Run the golden dataset through the agent and score it.

Reads ``golden_dataset.json`` locally, so no Langfuse account is needed.
Needs the app's services (Elasticsearch, Redis), a Gemini key and
JWT_SECRET_KEY (the app config requires it), because it runs the real agent.

    python run_golden_experiment.py                 # run + score, print report
    python run_golden_experiment.py --limit 5       # first 5 items only
    python run_golden_experiment.py --resume        # skip items already scored
    python run_golden_experiment.py --langfuse      # also log runs to Langfuse

Results are written to ``golden_results.json`` (override with --output).
"""
import argparse
import asyncio
import json
import os
from contextlib import nullcontext

from golden_scoring import (
    format_report,
    load_dataset,
    score_error,
    score_item,
    summarize,
)

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_dataset.json")
LANGFUSE_DATASET_NAME = "ecommerce-golden-set"


def non_negative_int(value):
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be 0 or greater")
    return n


def select_items(items, limit):
    # `if limit:` would treat 0 as "no limit" and run the whole dataset.
    return items if limit is None else items[:limit]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=DATASET_PATH, help="path to the golden dataset JSON")
    p.add_argument("--output", default="golden_results.json", help="where to write scores")
    p.add_argument("--limit", type=non_negative_int, default=None, help="only run the first N items")
    p.add_argument("--delay", type=float, default=2.0, help="seconds between items (rate limits)")
    p.add_argument("--resume", action="store_true", help="skip items already scored without error")
    p.add_argument("--langfuse", action="store_true", help="also log each run to the Langfuse dataset")
    p.add_argument("--run-name", default="golden-run", help="Langfuse run name (with --langfuse)")
    return p.parse_args()


def load_previous(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = json.load(f)
    return {s["id"]: s for s in data.get("scores", []) if not s.get("error")}


def save(path, scores):
    with open(path, "w") as f:
        json.dump({"summary": summarize(scores), "scores": scores}, f, indent=2)


def get_langfuse_items():
    """Map golden id -> Langfuse dataset item (only used with --langfuse)."""
    from langfuse import Langfuse, get_client
    from app.config import settings

    Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        base_url=settings.langfuse_base_url,
    )
    client = get_client()
    dataset = client.get_dataset(LANGFUSE_DATASET_NAME)
    return client, {(i.metadata or {}).get("id"): i for i in dataset.items}


async def main():
    args = parse_args()
    items = select_items(load_dataset(args.dataset), args.limit)

    # Imported late so --help and the scoring module don't need the app stack.
    from app.graph import chat_graph
    from search import init_es_index
    from cache import init_cache_index

    await init_es_index()
    await init_cache_index()

    lf_client, lf_items = (None, {})
    if args.langfuse:
        lf_client, lf_items = get_langfuse_items()

    previous = load_previous(args.output) if args.resume else {}
    scores = []

    for n, item in enumerate(items, 1):
        if item["id"] in previous:
            print(f"[{n}/{len(items)}] {item['id']} skipped (already scored)")
            scores.append(previous[item["id"]])
            continue

        lf_item = lf_items.get(item["id"])
        ctx = (
            lf_item.run(run_name=args.run_name, run_description="Scored golden run")
            if lf_item
            else nullcontext()
        )

        try:
            with ctx as root_span:
                result = await chat_graph.ainvoke({
                    "input": item["input"],
                    "chat_history": [],
                    "session_id": f"golden-{item['id']}",
                })
                tool_calls = result.get("tool_calls", [])
                if root_span is not None:
                    root_span.update(
                        input=item["input"],
                        output={"response": result.get("response", ""), "tool_calls": tool_calls},
                    )
            score = score_item(item, tool_calls)
            score["response"] = result.get("response", "")
            score["tool_calls"] = tool_calls
        except Exception as e:  # keep going: one failure shouldn't lose the run
            score = score_error(item, f"{type(e).__name__}: {e}")

        scores.append(score)
        save(args.output, scores)  # incremental, so --resume works after a crash

        status = "ERROR" if score.get("error") else (
            "ok" if score["tool_correct"] is not False and score["filters_correct"] is not False else "FAIL"
        )
        print(f"[{n}/{len(items)}] {item['id']} {status}")
        await asyncio.sleep(args.delay)

    if lf_client:
        lf_client.flush()

    summary = summarize(scores)
    print()
    print(format_report(scores, summary))
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
