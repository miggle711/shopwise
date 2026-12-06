"""Tests for the local-model golden runner (run_golden_local.py): the turn loop
is driven by fake model replies, so no server or model is needed."""

import io
import json

import pytest

import run_golden_local as runner

ITEM_FILTER = {
    "id": "g1",
    "type": "exact_filter",
    "input": "home and kitchen under $15",
    "expected_tool": "query_products",
    "expected_filters": {"category": "Home & Kitchen", "price_max": 15},
}
ITEM_SEMANTIC = {"id": "g2", "type": "semantic", "input": "gift for a musician", "expected_tool": "semantic_search"}


def _reply(*calls, content=""):
    """A chat-completions response; each call is (tool name, args)."""
    tool_calls = [
        {"id": f"call-{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
        for i, (n, a) in enumerate(calls)
    ]
    return {"choices": [{"message": {"content": content, "tool_calls": tool_calls or None}}]}


class FakeModel:
    """Returns the queued replies in order and records every request body."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def __call__(self, body):
        self.requests.append(json.loads(json.dumps(body)))  # a snapshot, since messages grow
        return self.replies.pop(0)


def _run(item, model, **overrides):
    kwargs = dict(
        post=model, model="m", system_prompt="SYSTEM", tools=[{"type": "function"}], category_reply="CATS"
    )
    return runner.run_item(item, **{**kwargs, **overrides})


def test_a_correct_first_call_is_scored_and_stops():
    model = FakeModel(_reply(("query_products", {"category": "Home & Kitchen", "price_max": 15})))

    score = _run(ITEM_FILTER, model)

    assert score["tool_correct"] is True and score["filters_correct"] is True
    assert len(model.requests) == 1


def test_list_categories_is_answered_and_the_model_gets_another_turn():
    model = FakeModel(
        _reply(("list_categories", {})),
        _reply(("query_products", {"category": "Home & Kitchen", "price_max": 15})),
    )

    score = _run(ITEM_FILTER, model)

    assert score["called_tools"] == ["list_categories", "query_products"]
    assert score["filters_correct"] is True
    second = model.requests[1]["messages"]
    assert second[-1] == {"role": "tool", "tool_call_id": "call-0", "content": "CATS"}
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"]


def test_any_other_tool_call_ends_the_item_without_a_second_request():
    model = FakeModel(_reply(("semantic_search", {"query": "gift for a musician"})))

    score = _run(ITEM_SEMANTIC, model)

    assert score["tool_correct"] is True
    assert len(model.requests) == 1


def test_a_wrong_filter_is_reported():
    model = FakeModel(_reply(("query_products", {"category": "Home and Kitchen", "price_max": 15})))

    score = _run(ITEM_FILTER, model)

    assert score["tool_correct"] is True
    assert score["filters_correct"] is False
    assert "Home and Kitchen" in score["filter_problems"][0]


def test_a_reply_with_no_tool_call_fails_the_item():
    model = FakeModel(_reply(content="Yes, we have plushies."))

    score = _run(ITEM_SEMANTIC, model)

    assert score["tool_correct"] is False
    assert score["called_tools"] == []


def test_list_categories_loops_stop_at_max_turns():
    model = FakeModel(*[_reply(("list_categories", {}))] * 5)

    score = _run(ITEM_FILTER, model, max_turns=2)

    assert len(model.requests) == 2
    assert score["tool_correct"] is False


def test_an_endpoint_error_counts_as_a_failure_not_a_skipped_item():
    def broken(body):
        raise ConnectionError("server is down")

    score = _run(ITEM_FILTER, broken)

    assert score["tool_correct"] is False
    assert score["filters_correct"] is False
    assert "ConnectionError" in score["error"]


def test_thinking_is_off_by_default_and_the_request_carries_the_prompt_and_tools():
    model = FakeModel(_reply(("semantic_search", {"query": "x"})), _reply(("semantic_search", {"query": "x"})))

    _run(ITEM_SEMANTIC, model)
    _run(ITEM_SEMANTIC, model, thinking=True)

    off, on = model.requests
    assert off["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in on
    assert off["messages"][0] == {"role": "system", "content": "SYSTEM"}
    assert off["messages"][1] == {"role": "user", "content": "gift for a musician"}
    assert off["tools"] == [{"type": "function"}] and off["temperature"] == 0


def test_the_system_prompt_is_the_agents(mock_embedding_model):
    prompt = runner.load_system_prompt()

    assert prompt.startswith("You are a helpful and professional ecommerce")
    assert "call list_categories first" in prompt


def test_the_tools_are_the_agents_and_the_category_reply_uses_the_schema_names(mock_embedding_model):
    names = [t["function"]["name"] for t in runner.build_tools()]
    reply = json.loads(runner.categories_reply())

    assert {"query_products", "semantic_search", "list_categories", "add_to_cart"} <= set(names)
    assert [c["name"] for c in reply["categories"]] == ["Electronics", "Home & Kitchen", "Sports & Outdoors", "Toys & Games"]


@pytest.mark.parametrize("flags", [["--limit", "-1"], ["--max-turns", "0"], ["--max-turns", "-2"]])
def test_counts_that_would_silently_skip_work_are_rejected(flags, capsys):
    with pytest.raises(SystemExit):
        runner.build_parser().parse_args(["--model", "m", *flags])

    assert "must be" in capsys.readouterr().err


def test_zero_limit_and_sensible_counts_are_accepted():
    args = runner.build_parser().parse_args(["--model", "m", "--limit", "0", "--max-turns", "1"])

    assert (args.limit, args.max_turns) == (0, 1)


def _captured_request(monkeypatch, **kwargs):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, *a):
            return b"{}"

    def fake_urlopen(request, timeout):
        seen["headers"] = {k.lower(): v for k, v in request.header_items()}
        return Response()

    monkeypatch.setattr(runner.urllib.request, "urlopen", fake_urlopen)
    runner.http_post("http://x/v1/chat/completions", 5, **kwargs)({"model": "m"})
    return seen["headers"]


def test_bearer_token_is_sent_only_when_a_key_is_given(monkeypatch):
    assert "authorization" not in _captured_request(monkeypatch)
    assert _captured_request(monkeypatch, api_key="k-123")["authorization"] == "Bearer k-123"


def test_requests_do_not_use_urllibs_default_user_agent(monkeypatch):
    assert "urllib" not in _captured_request(monkeypatch)["user-agent"].lower()


def test_negative_delay_is_rejected(capsys):
    with pytest.raises(SystemExit):
        runner.build_parser().parse_args(["--model", "m", "--delay", "-1"])

    assert "must be 0 or greater" in capsys.readouterr().err


def test_key_comes_from_the_environment_before_the_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text('GROQ_TEST_KEY="from-file"\nOTHER=1\n')
    monkeypatch.delenv("GROQ_TEST_KEY", raising=False)

    assert runner.resolve_api_key("GROQ_TEST_KEY", str(env_file)) == "from-file"
    monkeypatch.setenv("GROQ_TEST_KEY", "from-env")
    assert runner.resolve_api_key("GROQ_TEST_KEY", str(env_file)) == "from-env"


def test_missing_key_or_env_file_gives_none(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_TEST_KEY", raising=False)
    (tmp_path / ".env").write_text("OTHER=1\n")

    assert runner.resolve_api_key("GROQ_TEST_KEY", str(tmp_path / ".env")) is None
    assert runner.resolve_api_key("GROQ_TEST_KEY", str(tmp_path / "nope.env")) is None


def _rate_limited(retry_after, message=None):
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    body = json.dumps({"error": {"message": message}}).encode() if message else b"{}"
    return runner.urllib.error.HTTPError("http://x", 429, "Too Many Requests", headers, io.BytesIO(body))


class _Ok:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, *a):
        return b'{"ok": true}'


def test_a_rate_limited_request_waits_for_retry_after_and_retries(monkeypatch):
    outcomes = [_rate_limited("7"), _rate_limited(None), _Ok()]
    waits = []
    monkeypatch.setattr(runner.time, "sleep", waits.append)

    def fake_urlopen(request, timeout):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(runner.urllib.request, "urlopen", fake_urlopen)

    assert runner.http_post("http://x", 5)({"model": "m"}) == {"ok": True}
    assert waits == [7.0, 15.0]


def test_rate_limiting_that_never_clears_gives_up_and_other_errors_are_not_retried(monkeypatch):
    waits = []
    monkeypatch.setattr(runner.time, "sleep", waits.append)
    calls = []

    def always_429(request, timeout):
        calls.append(1)
        raise _rate_limited("1")

    monkeypatch.setattr(runner.urllib.request, "urlopen", always_429)
    with pytest.raises(runner.urllib.error.HTTPError):
        runner.http_post("http://x", 5)({})
    assert len(calls) == runner.MAX_RATE_LIMIT_RETRIES + 1

    calls.clear()

    def forbidden(request, timeout):
        calls.append(1)
        raise runner.urllib.error.HTTPError("http://x", 403, "Forbidden", {}, None)

    monkeypatch.setattr(runner.urllib.request, "urlopen", forbidden)
    with pytest.raises(runner.urllib.error.HTTPError):
        runner.http_post("http://x", 5)({})
    assert len(calls) == 1


def test_dataset_may_be_a_list_or_an_object_with_items(tmp_path):
    from golden_scoring import load_dataset

    as_list = tmp_path / "list.json"
    as_list.write_text(json.dumps([ITEM_SEMANTIC]))
    wrapped = tmp_path / "wrapped.json"
    wrapped.write_text(json.dumps({"about": "draft", "items": [ITEM_SEMANTIC, ITEM_FILTER]}))
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps({"items": "nope"}))

    assert load_dataset(str(as_list)) == [ITEM_SEMANTIC]
    assert load_dataset(str(wrapped)) == [ITEM_SEMANTIC, ITEM_FILTER]
    with pytest.raises(ValueError):
        load_dataset(str(broken))


def test_dataset_and_split_options_default_to_the_golden_set():
    args = runner.build_parser().parse_args(["--model", "m"])
    assert args.dataset == runner.DATASET_PATH and args.split is None

    args = runner.build_parser().parse_args(["--model", "m", "--dataset", "x.json", "--split", "heldout"])
    assert (args.dataset, args.split) == ("x.json", "heldout")


def _urlopen_raising(monkeypatch, error):
    waits, calls = [], []
    monkeypatch.setattr(runner.time, "sleep", waits.append)

    def fake_urlopen(request, timeout):
        calls.append(1)
        raise error

    monkeypatch.setattr(runner.urllib.request, "urlopen", fake_urlopen)
    return waits, calls


def test_a_retry_after_longer_than_the_cap_stops_the_run_without_waiting(monkeypatch):
    waits, calls = _urlopen_raising(monkeypatch, _rate_limited("406"))

    with pytest.raises(runner.QuotaExhausted):
        runner.http_post("http://x", 5)({})

    assert waits == [] and len(calls) == 1


def test_a_daily_limit_message_stops_the_run_even_with_a_short_retry_after(monkeypatch):
    message = "Rate limit reached on tokens per day (TPD): Limit 200000, Used 199415. Please try again in 6m45s."
    waits, calls = _urlopen_raising(monkeypatch, _rate_limited("5", message))

    with pytest.raises(runner.QuotaExhausted, match="tokens per day"):
        runner.http_post("http://x", 5)({})

    assert waits == [] and len(calls) == 1


def test_a_quota_error_is_not_scored_as_a_wrong_answer():
    def post(body):
        raise runner.QuotaExhausted("daily cap")

    with pytest.raises(runner.QuotaExhausted):
        _run(ITEM_SEMANTIC, post)


def test_the_run_stops_and_writes_nothing_when_the_quota_runs_out(tmp_path, monkeypatch):
    dataset, output = tmp_path / "d.json", tmp_path / "out.json"
    dataset.write_text(json.dumps([ITEM_SEMANTIC, ITEM_FILTER]))

    def quota_post(body):
        raise runner.QuotaExhausted("tokens per day exhausted")

    monkeypatch.setattr(runner, "http_post", lambda *a, **k: quota_post)
    monkeypatch.setattr(runner, "build_tools", lambda: [])
    monkeypatch.setattr(runner, "load_system_prompt", lambda: "prompt")
    monkeypatch.setattr(runner, "categories_reply", lambda: "{}")
    monkeypatch.setattr(
        runner.sys, "argv", ["run_golden_local.py", "--model", "m", "--dataset", str(dataset), "--output", str(output)]
    )

    with pytest.raises(SystemExit) as stopped:
        runner.main()

    assert "stopped before g2 (0 of 2 scored)" in str(stopped.value)
    assert "tokens per day exhausted" in str(stopped.value)
    assert not output.exists()


def test_the_system_prompt_does_not_quote_a_golden_input():
    """A prompt that quotes dataset items scores well for the wrong reason, and the held-out
    split stops meaning anything. Examples in the prompt must differ from every item."""
    from golden_scoring import load_dataset

    prompt = runner.load_system_prompt().lower()
    quoted = [i["id"] for i in load_dataset(runner.DATASET_PATH) if i["input"].strip().lower() in prompt]

    assert quoted == []


def _run_main(monkeypatch, tmp_path, argv_extra):
    """Run main() against one item with a stand-in endpoint; returns the key http_post was built with."""
    dataset = tmp_path / "d.json"
    dataset.write_text(json.dumps([ITEM_SEMANTIC]))
    seen = {}

    def fake_http_post(url, timeout, api_key=None):
        seen["api_key"] = api_key
        return lambda body: _reply(("semantic_search", {"query": "x"}))

    monkeypatch.setattr(runner, "http_post", fake_http_post)
    monkeypatch.setattr(runner, "build_tools", lambda: [])
    monkeypatch.setattr(runner, "load_system_prompt", lambda: "prompt")
    monkeypatch.setattr(runner, "categories_reply", lambda: "{}")
    monkeypatch.setattr(
        runner.sys,
        "argv",
        ["run_golden_local.py", "--model", "m", "--dataset", str(dataset), "--output", str(tmp_path / "o.json"), *argv_extra],
    )
    runner.main()
    return seen["api_key"]


def test_a_google_api_key_is_not_shadowed_by_the_placeholder(tmp_path, monkeypatch):
    # The runner sets a placeholder GOOGLE_API_KEY for app.config. Looking the real key up
    # afterwards found the placeholder first and sent it, so Gemini answered 400.
    env_file = tmp_path / ".env"
    env_file.write_text("GOOGLE_API_KEY=the-real-key\n")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    key = _run_main(monkeypatch, tmp_path, ["--api-key-env", "GOOGLE_API_KEY", "--env-file", str(env_file)])

    assert key == "the-real-key"


def test_no_key_is_sent_without_api_key_env(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    assert _run_main(monkeypatch, tmp_path, []) is None
