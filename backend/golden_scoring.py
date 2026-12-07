"""Scoring for the golden dataset.

Pure standard-library code (no LangChain/Langfuse imports) so it can be unit
tested and reused without the agent stack installed.

Two checks per item, both derived from the tool calls the agent actually made
(``result["tool_calls"]`` from the graph: ``[{"tool", "args", "result"}, ...]``):

* tool selection: was ``expected_tool`` called at least once? An item may also
  list ``also_accept_tools`` for requests where either tool gives the user a good
  answer (a bare product type like "tents": keyword or semantic search both work).
* filter accuracy: for ``query_products`` items, did the arguments match
  ``expected_filters``?
"""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

NUMERIC_FILTERS = {"price_min", "price_max", "rating_min"}
# The keyword filter is matched loosely: "camera equipment" satisfies an
# expected "camera", since the extra word doesn't change what the user asked for.
KEYWORD_FILTERS = {"search"}
# Arguments that are not filters: a page size isn't a constraint the user asked
# for. Models copy ``limit`` from semantic_search onto query_products, whose
# schema has no such field and drops it, so it can't change what comes back.
IGNORED_ARGS = {"limit"}


def _value_matches(key: str, want: Any, got: Any) -> bool:
    if key in NUMERIC_FILTERS:
        try:
            return math.isclose(float(got), float(want), abs_tol=1e-9)
        except (TypeError, ValueError):
            return False
    if key in KEYWORD_FILTERS:
        return str(want).lower() in str(got).lower()
    return str(got).strip().lower() == str(want).strip().lower()


def _filters_match(expected: Dict[str, Any], actual: Dict[str, Any]) -> Dict[str, Any]:
    """Compare one tool call's args to the expected filters.

    Every expected key must match, and the call must not add filters the user
    never asked for (an extra constraint changes which products come back).
    Args the model left as ``None`` are treated as not provided, and
    IGNORED_ARGS (page size) are not filters. An expected value may be a list
    of exact accepted values (see "over $30" in the dataset: 30 or 30.01).
    """
    actual = {k: v for k, v in actual.items() if v is not None and k not in IGNORED_ARGS}
    problems: List[str] = []

    for key, want in expected.items():
        if key not in actual:
            problems.append(f"missing {key}={want!r}")
            continue
        got = actual[key]
        # A list is a set of exact accepted values: the dataset says which readings count.
        if any(_value_matches(key, w, got) for w in (want if isinstance(want, list) else [want])):
            continue
        problems.append(f"{key}: expected {want!r}, got {got!r}")

    for key in actual:
        if key not in expected:
            problems.append(f"unexpected {key}={actual[key]!r}")

    return {"match": not problems, "problems": problems}


def score_item(item: Dict[str, Any], tool_calls: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Score one golden item against the tool calls the agent made."""
    expected_tool: Optional[str] = item.get("expected_tool")
    expected_filters: Optional[Dict[str, Any]] = item.get("expected_filters")
    also_accept: List[str] = item.get("also_accept_tools") or []
    called = [c.get("tool") for c in tool_calls]

    tool_correct: Optional[bool] = None
    if expected_tool:
        tool_correct = expected_tool in called or any(t in called for t in also_accept)

    # Filters are only scored where the dataset defines them.
    filters_correct: Optional[bool] = None
    filter_problems: List[str] = []
    if expected_tool and expected_filters is not None:
        candidates = [c for c in tool_calls if c.get("tool") == expected_tool]
        if not candidates and tool_correct:
            # Only an accepted alternative tool ran, and it takes no filters to
            # check, so there is nothing to score (the item leaves the denominator).
            pass
        elif not candidates:
            filters_correct = False
            filter_problems = [f"{expected_tool} was never called"]
        else:
            # Credit the best attempt, so an exploratory first call doesn't
            # hide a correct final one.
            attempts = [_filters_match(expected_filters, c.get("args") or {}) for c in candidates]
            best = next((a for a in attempts if a["match"]), attempts[-1])
            filters_correct = best["match"]
            filter_problems = best["problems"]

    return {
        "id": item.get("id"),
        "type": item.get("type"),
        "input": item.get("input"),
        "expected_tool": expected_tool,
        "called_tools": called,
        "tool_correct": tool_correct,
        "filters_correct": filters_correct,
        "filter_problems": filter_problems,
    }


def score_error(item: Dict[str, Any], error: str) -> Dict[str, Any]:
    """Score an item whose agent run raised (e.g. quota exhaustion).

    Counted as a failure on every check the item defines, so a flaky run can't
    quietly inflate accuracy by dropping hard items from the denominator.
    """
    result = score_item(item, [])
    result["tool_correct"] = False if item.get("expected_tool") else None
    result["filters_correct"] = (
        False if item.get("expected_tool") and item.get("expected_filters") is not None else None
    )
    result["filter_problems"] = []
    result["error"] = error
    return result


def _rate(values: List[Optional[bool]]) -> Dict[str, Any]:
    scored = [v for v in values if v is not None]
    passed = sum(1 for v in scored if v)
    return {
        "passed": passed,
        "total": len(scored),
        "accuracy": (passed / len(scored)) if scored else None,
    }


def summarize(scores: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Overall and per-type accuracy. Items that errored count as failures."""
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for s in scores:
        by_type.setdefault(s.get("type") or "unknown", []).append(s)

    return {
        "items": len(scores),
        "errors": sum(1 for s in scores if s.get("error")),
        "tool_selection": _rate([s["tool_correct"] for s in scores]),
        "filters": _rate([s["filters_correct"] for s in scores]),
        "by_type": {
            t: {
                "items": len(group),
                "tool_selection": _rate([s["tool_correct"] for s in group]),
                "filters": _rate([s["filters_correct"] for s in group]),
            }
            for t, group in sorted(by_type.items())
        },
    }


def load_dataset(path: str) -> List[Dict[str, Any]]:
    """The items in a dataset file: a JSON list, or an object with an ``items`` list."""
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        if not isinstance(data.get("items"), list):
            raise ValueError(f"{path}: expected a list or an object with an 'items' list")
        return data["items"]
    return data


def _fmt(rate: Dict[str, Any]) -> str:
    if rate["total"] == 0:
        return "n/a"
    return f"{rate['passed']}/{rate['total']} ({rate['accuracy']:.0%})"


def format_report(scores: List[Dict[str, Any]], summary: Dict[str, Any]) -> str:
    lines = [
        f"Golden dataset: {summary['items']} items, {summary['errors']} errored",
        f"  Tool selection : {_fmt(summary['tool_selection'])}",
        f"  Filter accuracy: {_fmt(summary['filters'])}",
        "",
        "By type:",
    ]
    for t, g in summary["by_type"].items():
        lines.append(f"  {t:<24} tool {_fmt(g['tool_selection']):<12} filters {_fmt(g['filters'])}")

    failures = [
        s for s in scores
        if s.get("error") or s["tool_correct"] is False or s["filters_correct"] is False
    ]
    if failures:
        lines += ["", "Failures:"]
        for s in failures:
            if s.get("error"):
                lines.append(f"  {s['id']}  ERROR {s['error']}")
                continue
            detail = "; ".join(s["filter_problems"]) or f"called {s['called_tools']}"
            lines.append(f"  {s['id']}  {s['input']!r}: {detail}")
    return "\n".join(lines)
