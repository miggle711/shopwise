import json
import os

from golden_scoring import (
    format_report,
    load_dataset,
    score_error,
    score_item,
    summarize,
)

DATASET_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "golden_dataset.json")
KNOWN_TOOLS = {"query_products", "semantic_search", "search_reviews", "view_order_history", "view_cart"}


def _item(**overrides):
    base = {
        "id": "g1",
        "type": "exact_filter",
        "input": "electronics under $20",
        "expected_tool": "query_products",
        "expected_filters": {"category": "Electronics", "price_max": 20},
    }
    base.update(overrides)
    return base


def _call(tool, **args):
    return {"tool": tool, "args": args, "result": "{}"}


def test_correct_tool_and_filters_pass():
    s = score_item(_item(), [_call("query_products", category="Electronics", price_max=20.0)])
    assert s["tool_correct"] is True
    assert s["filters_correct"] is True
    assert s["filter_problems"] == []


def test_wrong_tool_fails_both_checks():
    s = score_item(_item(), [_call("semantic_search", query="cheap electronics")])
    assert s["tool_correct"] is False
    assert s["filters_correct"] is False
    assert "never called" in s["filter_problems"][0]


def test_no_tool_calls_fails():
    s = score_item(_item(), [])
    assert s["tool_correct"] is False
    assert s["filters_correct"] is False


def test_extra_tool_calls_are_allowed_when_expected_tool_is_also_called():
    calls = [
        _call("list_categories"),
        _call("query_products", category="Electronics", price_max=20),
    ]
    s = score_item(_item(), calls)
    assert s["tool_correct"] is True
    assert s["filters_correct"] is True


def test_wrong_filter_value_is_reported():
    s = score_item(_item(), [_call("query_products", category="Electronics", price_max=50)])
    assert s["tool_correct"] is True
    assert s["filters_correct"] is False
    assert "price_max" in s["filter_problems"][0]


def test_missing_filter_is_reported():
    s = score_item(_item(), [_call("query_products", category="Electronics")])
    assert s["filters_correct"] is False
    assert "missing price_max" in s["filter_problems"][0]


def test_unrequested_extra_filter_fails():
    s = score_item(
        _item(),
        [_call("query_products", category="Electronics", price_max=20, rating_min=4.0)],
    )
    assert s["filters_correct"] is False
    assert "unexpected rating_min" in s["filter_problems"][0]


def test_page_size_is_not_an_unrequested_filter():
    # Models copy limit from semantic_search; query_products drops it, so it changes nothing.
    s = score_item(_item(), [_call("query_products", category="Electronics", price_max=20, limit=10)])
    assert s["filters_correct"] is True
    assert s["filter_problems"] == []


def test_a_real_extra_filter_still_fails_next_to_a_page_size():
    s = score_item(_item(), [_call("query_products", category="Electronics", price_max=20, rating_min=4.5, limit=10)])
    assert s["filters_correct"] is False
    assert s["filter_problems"] == ["unexpected rating_min=4.5"]


def test_page_size_does_not_stand_in_for_a_missing_filter():
    s = score_item(_item(), [_call("query_products", category="Electronics", limit=20)])
    assert s["filters_correct"] is False
    assert "missing price_max=20" in s["filter_problems"][0]


def _over_30():
    return _item(expected_filters={"category": "Home & Kitchen", "price_min": [30, 30.01]})


def test_a_list_of_accepted_values_takes_either_exact_value():
    for price in (30, 30.01):
        s = score_item(_over_30(), [_call("query_products", category="Home & Kitchen", price_min=price)])
        assert s["filters_correct"] is True, price


def test_a_list_does_not_accept_the_wrong_direction_or_a_value_not_listed():
    for price in (29.99, 30.02, 31):
        s = score_item(_over_30(), [_call("query_products", category="Home & Kitchen", price_min=price)])
        assert s["filters_correct"] is False, price
        assert "price_min: expected [30, 30.01]" in s["filter_problems"][0]


def test_a_plain_number_is_still_exact():
    # "between $50 and $100" has no accepted alternatives: 50.01 is a narrower search than asked for.
    item = _item(expected_filters={"category": "Electronics", "price_min": 50, "price_max": 100})
    assert score_item(item, [_call("query_products", category="Electronics", price_min=50, price_max=100)])["filters_correct"]
    assert not score_item(item, [_call("query_products", category="Electronics", price_min=50.01, price_max=100)])["filters_correct"]


def test_a_missing_filter_is_still_missing_when_a_list_was_expected():
    s = score_item(_over_30(), [_call("query_products", category="Home & Kitchen")])
    assert s["filters_correct"] is False
    assert "missing price_min=[30, 30.01]" in s["filter_problems"][0]


def test_none_args_are_treated_as_not_provided():
    s = score_item(
        _item(),
        [_call("query_products", category="Electronics", price_max=20, price_min=None, search=None)],
    )
    assert s["filters_correct"] is True


def test_category_match_is_case_insensitive():
    s = score_item(_item(), [_call("query_products", category="electronics", price_max=20)])
    assert s["filters_correct"] is True


def test_keyword_filter_allows_extra_words_around_expected_term():
    item = _item(expected_filters={"search": "camera"})
    s = score_item(item, [_call("query_products", search="Camera equipment")])
    assert s["filters_correct"] is True


def test_keyword_filter_fails_when_expected_term_absent():
    item = _item(expected_filters={"search": "camera"})
    s = score_item(item, [_call("query_products", search="phone")])
    assert s["filters_correct"] is False


def test_best_attempt_is_credited_when_agent_retries():
    calls = [
        _call("query_products", category="Electronics", price_max=100),
        _call("query_products", category="Electronics", price_max=20),
    ]
    s = score_item(_item(), calls)
    assert s["filters_correct"] is True


def test_semantic_item_has_no_filter_score():
    item = {
        "id": "g2",
        "type": "semantic",
        "input": "gift for a musician",
        "expected_tool": "semantic_search",
    }
    s = score_item(item, [_call("semantic_search", query="gift for a musician")])
    assert s["tool_correct"] is True
    assert s["filters_correct"] is None


def test_error_item_counts_as_failure_on_defined_checks():
    s = score_error(_item(), "429 quota exceeded")
    assert s["tool_correct"] is False
    assert s["filters_correct"] is False
    assert s["error"] == "429 quota exceeded"


def test_error_on_semantic_item_has_no_filter_score():
    item = {"id": "g2", "type": "semantic", "input": "x", "expected_tool": "semantic_search"}
    s = score_error(item, "boom")
    assert s["tool_correct"] is False
    assert s["filters_correct"] is None


def test_summary_overall_and_by_type():
    scores = [
        score_item(_item(id="a"), [_call("query_products", category="Electronics", price_max=20)]),
        score_item(_item(id="b"), [_call("semantic_search", query="x")]),
        score_item(
            {"id": "c", "type": "semantic", "input": "y", "expected_tool": "semantic_search"},
            [_call("semantic_search", query="y")],
        ),
    ]
    summary = summarize(scores)
    assert summary["items"] == 3
    assert summary["tool_selection"] == {"passed": 2, "total": 3, "accuracy": 2 / 3}
    # filters are only defined for the two exact_filter items
    assert summary["filters"] == {"passed": 1, "total": 2, "accuracy": 0.5}
    assert summary["by_type"]["semantic"]["tool_selection"]["passed"] == 1
    assert summary["by_type"]["semantic"]["filters"]["total"] == 0


def test_summary_counts_errors():
    scores = [score_error(_item(), "boom")]
    summary = summarize(scores)
    assert summary["errors"] == 1
    assert summary["tool_selection"]["accuracy"] == 0.0


def test_report_lists_failures_and_is_serializable():
    scores = [score_item(_item(), [_call("query_products", category="Electronics", price_max=50)])]
    summary = summarize(scores)
    report = format_report(scores, summary)
    assert "Failures:" in report
    assert "price_max" in report
    json.dumps({"scores": scores, "summary": summary})


def test_golden_dataset_is_scorable():
    """Guards the dataset format the scorer depends on."""
    items = load_dataset(DATASET_PATH)
    assert items
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids))
    for i in items:
        assert i["expected_tool"] in KNOWN_TOOLS, i["id"]
        if i["expected_tool"] == "query_products":
            assert i.get("expected_filters"), i["id"]
        for alt in i.get("also_accept_tools", []):
            assert alt in KNOWN_TOOLS and alt != i["expected_tool"], i["id"]


def test_golden_dataset_has_unique_inputs_and_a_split_on_every_item():
    items = load_dataset(DATASET_PATH)
    inputs = [i["input"].strip().lower() for i in items]
    # The same text with two labels would make one of them fail on every model.
    assert len(inputs) == len(set(inputs))
    assert {i.get("split") for i in items} == {"dev", "heldout"}
    assert all(i["split"] in {"dev", "heldout"} for i in items)
    heldout_types = {i["type"] for i in items if i["split"] == "heldout"}
    assert {"exact_filter", "exact_filter_keyword", "semantic"} <= heldout_types


def test_select_items_honors_every_limit_including_zero():
    from run_golden_experiment import select_items

    items = [1, 2, 3]
    assert select_items(items, None) == [1, 2, 3]
    assert select_items(items, 2) == [1, 2]
    assert select_items(items, 0) == []


def test_limit_argument_rejects_negative_values():
    import argparse

    import pytest

    from run_golden_experiment import non_negative_int

    assert non_negative_int("0") == 0
    with pytest.raises(argparse.ArgumentTypeError):
        non_negative_int("-1")


def test_golden_dataset_price_lists_only_accept_the_stated_number_or_the_strict_reading():
    """Search is inclusive (gte/lte), so "over $30" may be 30 or 30.01 and "under $20" 20 or 19.99.
    A list that accepts anything else would hide a wrong-direction answer."""
    for i in load_dataset(DATASET_PATH):
        for key, want in (i.get("expected_filters") or {}).items():
            if not isinstance(want, list):
                continue
            assert key in {"price_min", "price_max"}, (i["id"], key)
            stated, strict = want
            expected_strict = round(stated + 0.01, 2) if key == "price_min" else round(stated - 0.01, 2)
            assert strict == expected_strict, (i["id"], want)
            assert "between" not in i["input"].lower(), i["id"]  # inclusive wording stays exact


BARE_NOUN = {
    "id": "b1", "type": "exact_filter_keyword", "input": "tents",
    "expected_tool": "query_products", "also_accept_tools": ["semantic_search"],
    "expected_filters": {"search": "tent"},
}


def test_an_accepted_alternative_tool_counts_as_a_correct_tool_choice():
    result = score_item(BARE_NOUN, [{"tool": "semantic_search", "args": {"query": "tents"}}])

    assert result["tool_correct"] is True
    # semantic_search takes no filters, so there is nothing to score
    assert result["filters_correct"] is None
    assert result["filter_problems"] == []


def test_the_expected_tool_is_still_scored_on_its_filters_when_an_alternative_is_accepted():
    good = score_item(BARE_NOUN, [{"tool": "query_products", "args": {"search": "tent"}}])
    extra = score_item(BARE_NOUN, [{"tool": "query_products", "args": {"search": "tent", "category": "Sports & Outdoors"}}])

    assert good["tool_correct"] is True and good["filters_correct"] is True
    assert extra["tool_correct"] is True and extra["filters_correct"] is False


def test_a_tool_outside_the_accepted_set_still_fails():
    result = score_item(BARE_NOUN, [{"tool": "search_reviews", "args": {"query": "tents"}}])

    assert result["tool_correct"] is False
    assert result["filters_correct"] is False


def test_an_item_without_alternatives_still_requires_its_expected_tool():
    item = {**BARE_NOUN}
    del item["also_accept_tools"]

    assert score_item(item, [{"tool": "semantic_search", "args": {}}])["tool_correct"] is False
