import importlib
import sys
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import Request
from langchain_core.chat_history import InMemoryChatMessageHistory


@contextmanager
def _fake_span():
    """Stand-in for langfuse_client.start_as_current_span(...) as used
    (route calls span.update(...) inside the with-block)."""
    yield MagicMock()


@pytest.fixture
def chat_test_app(mocker):
    # ES/Redis index init now runs inside app.main's lifespan context
    # manager (needed so the async clients bind to uvicorn's actual event
    # loop rather than a throwaway one — see #41), which httpx.ASGITransport
    # does not trigger by default, so no ES/Redis mocking is needed here
    # for the app to import cleanly.
    #
    # run_migrations() (Postgres Phase 1) still runs at plain import time
    # (it must stay sync — see db.py's docstring) and would otherwise try
    # to connect to a real database — no-op it here since this test suite
    # only cares about the chat route -> LangGraph wiring.
    mocker.patch("db.run_migrations")

    # Force a fresh import for each test so route-level patches apply against a
    # clean module instance instead of one cached by previous tests.
    for module_name in ["app.main", "app.routes.chat"]:
        sys.modules.pop(module_name, None)

    main = importlib.import_module("app.main")
    chat_module = importlib.import_module("app.routes.chat")

    # Rate limiting is not part of these tests; disable it so the assertions stay
    # focused on the chat route -> LangGraph wiring.
    main.app.state.limiter.enabled = False
    chat_module.limiter.enabled = False
    return main.app, chat_module


@pytest.mark.anyio
async def test_chat_route_uses_langgraph_and_preserves_response_shape(mocker, chat_test_app):
    app, chat_module = chat_test_app
    history = InMemoryChatMessageHistory()

    # Replace persistence and summarisation edges with deterministic fakes so the
    # test isolates the route contract rather than downstream integrations.
    mocker.patch.object(
        chat_module,
        "get_or_create_conversation",
        return_value={"history": history},
    )
    mocker.patch.object(chat_module, "maybe_summarise", return_value=(None, []))
    save_messages = mocker.patch.object(chat_module, "save_messages")

    # Freeze trace/callback creation so we can assert the exact config passed into
    # the graph invocation. create_trace_id is mocked to a non-hex placeholder,
    # so start_as_current_span/update_current_trace (which validate trace_id as
    # 32-char hex against the real Langfuse client) must be mocked too.
    mocker.patch.object(chat_module.langfuse_client, "create_trace_id", return_value="trace-123")
    mocker.patch.object(chat_module.langfuse_client, "start_as_current_span", side_effect=lambda **kw: _fake_span())
    mocker.patch.object(chat_module.langfuse_client, "update_current_trace")
    handler = object()
    mocker.patch.object(chat_module, "CallbackHandler", return_value=handler)

    # This is the core seam under test: the HTTP route should call LangGraph and
    # read the assistant text from the graph's "response" field.
    invoke = mocker.patch.object(
        chat_module.chat_graph,
        "ainvoke",
        AsyncMock(return_value={"intent": "small_talk", "response": "GRAPH_WIRED_SENTINEL"}),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/chat",
            json={"session_id": "conv-1", "message": "hello"},
        )

    # The public API shape should remain unchanged even though the backend now
    # delegates response generation to LangGraph.
    assert response.status_code == 200
    assert response.json() == {
        "session_id": "conv-1",
        "response": "GRAPH_WIRED_SENTINEL",
        "message_count": 1,
        "trace_id": "trace-123",
    }

    # Prove the route sends the expected graph state and callback config, rather
    # than bypassing the graph or calling an older agent entry point.
    invoke.assert_called_once_with(
        {"input": "hello", "chat_history": [], "session_id": "conv-1", "user_id": None},
        config={"callbacks": [handler]},
    )

    # The route should still persist both sides of the exchange: the user message
    # and the assistant response produced by the graph.
    save_messages.assert_called_once()
    save_args = save_messages.call_args.args
    assert save_args[0] == "conv-1"
    assert len(save_args[1]) == 2
    assert save_args[1][0].content == "hello"
    assert save_args[1][1].content == "GRAPH_WIRED_SENTINEL"


@pytest.mark.anyio
async def test_chat_stream_route_uses_langgraph_and_preserves_sse_contract(mocker, chat_test_app):
    app, chat_module = chat_test_app
    history = InMemoryChatMessageHistory()

    # Keep the stream test isolated from real storage/summarisation so it only
    # verifies the route's streaming contract and graph integration.
    mocker.patch.object(
        chat_module,
        "get_or_create_conversation",
        return_value={"history": history},
    )
    mocker.patch.object(chat_module, "maybe_summarise", return_value=(None, []))
    save_messages = mocker.patch.object(chat_module, "save_messages")

    # Stabilise trace and callback dependencies so the streamed events and invoke
    # config are fully assertable. See the non-streaming test above for why
    # start_as_current_span/update_current_trace need mocking too.
    mocker.patch.object(chat_module.langfuse_client, "create_trace_id", return_value="trace-stream")
    mocker.patch.object(chat_module.langfuse_client, "start_as_current_span", side_effect=lambda **kw: _fake_span())
    mocker.patch.object(chat_module.langfuse_client, "update_current_trace")
    handler = object()
    mocker.patch.object(chat_module, "CallbackHandler", return_value=handler)

    # The streaming route currently performs one graph invocation and wraps that
    # result into the existing SSE protocol.
    invoke = mocker.patch.object(
        chat_module.chat_graph,
        "ainvoke",
        AsyncMock(return_value={"intent": "product_details", "response": "GRAPH_STREAM_SENTINEL"}),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/chat/stream",
            json={"session_id": "conv-2", "message": "show me shoes"},
        )

    # Preserve the content type and SSE event order expected by the frontend:
    # trace metadata first, then assistant text, then the terminal [DONE] marker.
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    lines = [line for line in response.text.splitlines() if line]
    assert lines == [
        'data: {"trace_id": "trace-stream"}',
        'data: {"text": "GRAPH_STREAM_SENTINEL"}',
        "data: [DONE]",
    ]

    # The stream route should still route through LangGraph with the same message
    # payload and callback wiring as the non-streaming endpoint.
    invoke.assert_called_once_with(
        {"input": "show me shoes", "chat_history": [], "session_id": "conv-2", "user_id": None},
        config={"callbacks": [handler]},
    )

    # Even in streaming mode, the conversation history should persist the exact
    # user/assistant pair returned through the SSE response.
    save_messages.assert_called_once()
    save_args = save_messages.call_args.args
    assert save_args[0] == "conv-2"
    assert len(save_args[1]) == 2
    assert save_args[1][0].content == "show me shoes"
    assert save_args[1][1].content == "GRAPH_STREAM_SENTINEL"


@pytest.mark.anyio
async def test_chat_route_returns_502_when_graph_reports_error(mocker, chat_test_app):
    """A real classification failure (e.g. quota exhaustion) must surface as
    an actual error, not a 200 OK carrying clarify_node's placeholder text
    indistinguishable from a genuine successful reply (#77)."""
    app, chat_module = chat_test_app
    history = InMemoryChatMessageHistory()

    mocker.patch.object(
        chat_module,
        "get_or_create_conversation",
        return_value={"history": history},
    )
    mocker.patch.object(chat_module, "maybe_summarise", return_value=(None, []))
    save_messages = mocker.patch.object(chat_module, "save_messages")

    mocker.patch.object(chat_module.langfuse_client, "create_trace_id", return_value="trace-error")
    mocker.patch.object(chat_module.langfuse_client, "start_as_current_span", side_effect=lambda **kw: _fake_span())
    mocker.patch.object(chat_module.langfuse_client, "update_current_trace")
    mocker.patch.object(chat_module, "CallbackHandler", return_value=object())

    mocker.patch.object(
        chat_module.chat_graph,
        "ainvoke",
        AsyncMock(return_value={
            "intent": "clarify",
            "error": True,
            "response": "response from graph - clarify node placeholder",
        }),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/chat",
            json={"session_id": "conv-error", "message": "hello"},
        )

    assert response.status_code == 502
    # The failed turn should not get persisted as if it were a real exchange.
    save_messages.assert_not_called()


@pytest.mark.anyio
async def test_chat_stream_route_sends_error_event_when_graph_reports_error(mocker, chat_test_app):
    app, chat_module = chat_test_app
    history = InMemoryChatMessageHistory()

    mocker.patch.object(
        chat_module,
        "get_or_create_conversation",
        return_value={"history": history},
    )
    mocker.patch.object(chat_module, "maybe_summarise", return_value=(None, []))
    save_messages = mocker.patch.object(chat_module, "save_messages")

    mocker.patch.object(chat_module.langfuse_client, "create_trace_id", return_value="trace-stream-error")
    mocker.patch.object(chat_module.langfuse_client, "start_as_current_span", side_effect=lambda **kw: _fake_span())
    mocker.patch.object(chat_module.langfuse_client, "update_current_trace")
    mocker.patch.object(chat_module, "CallbackHandler", return_value=object())

    mocker.patch.object(
        chat_module.chat_graph,
        "ainvoke",
        AsyncMock(return_value={
            "intent": "clarify",
            "error": True,
            "response": "response from graph - clarify node placeholder",
        }),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/chat/stream",
            json={"session_id": "conv-stream-error", "message": "hello"},
        )

    assert response.status_code == 200
    lines = [line for line in response.text.splitlines() if line]
    assert lines == [
        'data: {"trace_id": "trace-stream-error"}',
        'data: {"error": "Failed to process message, please try again."}',
    ]
    # No [DONE] marker and nothing persisted — the failed turn is not a real exchange.
    save_messages.assert_not_called()


@pytest.mark.anyio
async def test_chat_route_passes_jwt_user_id_to_graph_not_the_body_session_id(mocker, chat_test_app):
    """Chat-triggered cart/order tools must act as the authenticated user.
    The identity handed to the graph comes from the verified JWT; a
    client-supplied session_id (here pointing at someone else's guest
    session) must not decide whose cart a tool touches."""
    from auth import create_access_token

    app, chat_module = chat_test_app
    mocker.patch.object(
        chat_module, "get_or_create_conversation", return_value={"history": InMemoryChatMessageHistory()}
    )
    mocker.patch.object(chat_module, "get_session", return_value=MagicMock())
    mocker.patch.object(chat_module, "load_preferences", return_value=None)
    mocker.patch.object(chat_module, "schedule_preference_update")
    mocker.patch.object(chat_module, "maybe_summarise", return_value=(None, []))
    mocker.patch.object(chat_module, "save_messages")
    mocker.patch.object(chat_module.langfuse_client, "create_trace_id", return_value="trace-auth")
    mocker.patch.object(chat_module.langfuse_client, "start_as_current_span", side_effect=lambda **kw: _fake_span())
    mocker.patch.object(chat_module.langfuse_client, "update_current_trace")
    mocker.patch.object(chat_module, "CallbackHandler", return_value=object())
    invoke = mocker.patch.object(
        chat_module.chat_graph, "ainvoke", AsyncMock(return_value={"intent": "small_talk", "response": "ok"})
    )

    token = create_access_token(42)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/chat",
            json={"session_id": "victim-guest-session", "message": "add the widget to my cart"},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 200
    state = invoke.call_args.args[0]
    assert state["user_id"] == 42


@pytest.mark.anyio
async def test_chat_stream_route_passes_jwt_user_id_to_graph_not_the_body_session_id(mocker, chat_test_app):
    """Same guarantee as the /chat test above, for the separate streaming
    code path: the graph gets the verified JWT's user_id, and a body
    session_id naming someone else's guest session doesn't change that."""
    from auth import create_access_token

    app, chat_module = chat_test_app
    mocker.patch.object(
        chat_module, "get_or_create_conversation", return_value={"history": InMemoryChatMessageHistory()}
    )
    mocker.patch.object(chat_module, "get_session", return_value=MagicMock())
    mocker.patch.object(chat_module, "load_preferences", return_value=None)
    mocker.patch.object(chat_module, "schedule_preference_update")
    mocker.patch.object(chat_module, "maybe_summarise", return_value=(None, []))
    mocker.patch.object(chat_module, "save_messages")
    mocker.patch.object(chat_module.langfuse_client, "create_trace_id", return_value="trace-stream-auth")
    mocker.patch.object(chat_module.langfuse_client, "start_as_current_span", side_effect=lambda **kw: _fake_span())
    mocker.patch.object(chat_module.langfuse_client, "update_current_trace")
    mocker.patch.object(chat_module, "CallbackHandler", return_value=object())
    invoke = mocker.patch.object(
        chat_module.chat_graph, "ainvoke", AsyncMock(return_value={"intent": "small_talk", "response": "ok"})
    )

    token = create_access_token(42)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post(
            "/chat/stream",
            json={"session_id": "victim-guest-session", "message": "add the widget to my cart"},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    state = invoke.call_args.args[0]
    assert state["user_id"] == 42


def test_chat_rate_limit_defaults_to_20_per_minute_and_reads_the_env_var(monkeypatch):
    from app.config import Settings

    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    monkeypatch.setenv("JWT_SECRET_KEY", "x")
    monkeypatch.delenv("CHAT_RATE_LIMIT", raising=False)
    assert Settings(_env_file=None).chat_rate_limit == "20/minute"

    monkeypatch.setenv("CHAT_RATE_LIMIT", "5/minute")
    assert Settings(_env_file=None).chat_rate_limit == "5/minute"


@pytest.mark.anyio
async def test_chat_rate_limit_is_read_at_request_time_not_at_decoration(mocker, chat_test_app):
    """The limit callable is evaluated per request, so a deploy can tighten
    CHAT_RATE_LIMIT without code changes. The route below is decorated first
    and the setting is changed afterwards: if slowapi captured the value at
    decoration time, the third request would still succeed."""
    from fastapi import FastAPI
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.errors import RateLimitExceeded
    from slowapi.util import get_remote_address

    _, chat_module = chat_test_app

    limiter = Limiter(key_func=get_remote_address, storage_uri="memory://")
    app = FastAPI()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    @app.get("/ping")
    @limiter.limit(chat_module._chat_rate_limit)
    async def ping(request: Request):
        return {"ok": True}

    mocker.patch.object(chat_module.settings, "chat_rate_limit", "2/minute")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        statuses = [(await client.get("/ping")).status_code for _ in range(3)]

    assert statuses == [200, 200, 429]


def _wire_chat(mocker, chat_module, graph_result):
    """The same fakes the tests above use, with a chosen graph result."""
    history = InMemoryChatMessageHistory()
    mocker.patch.object(chat_module, "get_or_create_conversation", return_value={"history": history})
    mocker.patch.object(chat_module, "maybe_summarise", return_value=(None, []))
    save_messages = mocker.patch.object(chat_module, "save_messages")
    mocker.patch.object(chat_module.langfuse_client, "create_trace_id", return_value="trace-x")
    mocker.patch.object(chat_module.langfuse_client, "start_as_current_span", side_effect=lambda **kw: _fake_span())
    mocker.patch.object(chat_module.langfuse_client, "update_current_trace")
    mocker.patch.object(chat_module, "CallbackHandler", return_value=object())
    mocker.patch.object(chat_module.chat_graph, "ainvoke", AsyncMock(return_value=graph_result))
    return save_messages


@pytest.mark.anyio
async def test_chat_route_does_not_save_a_clarify_placeholder_to_the_history(mocker, chat_test_app):
    # A saved placeholder made the classifier clarify every later order question.
    app, chat_module = chat_test_app
    save_messages = _wire_chat(mocker, chat_module, {"intent": "clarify", "response": "PLACEHOLDER"})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post("/chat", json={"session_id": "conv-3", "message": "what are my orders?"})

    assert response.status_code == 200
    assert response.json()["response"] == "PLACEHOLDER"  # the user still sees the reply
    save_messages.assert_not_called()


@pytest.mark.anyio
async def test_chat_stream_route_does_not_save_a_clarify_placeholder_to_the_history(mocker, chat_test_app):
    app, chat_module = chat_test_app
    save_messages = _wire_chat(mocker, chat_module, {"intent": "clarify", "response": "PLACEHOLDER"})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post("/chat/stream", json={"session_id": "conv-4", "message": "what are my orders?"})

    assert 'data: {"text": "PLACEHOLDER"}' in response.text
    save_messages.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("intent", ["product_details", "small_talk", "sensitive_topic"])
async def test_chat_route_still_saves_the_other_intents(mocker, chat_test_app, intent):
    app, chat_module = chat_test_app
    save_messages = _wire_chat(mocker, chat_module, {"intent": intent, "response": "REPLY"})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        await client.post("/chat", json={"session_id": "conv-5", "message": "hello"})

    save_messages.assert_called_once()


@pytest.mark.anyio
async def test_chat_route_extracts_preferences_for_a_logged_in_user_after_a_real_reply(mocker, chat_test_app):
    from auth import create_access_token

    app, chat_module = chat_test_app
    schedule = mocker.patch.object(chat_module, "schedule_preference_update")
    mocker.patch.object(chat_module, "get_session", return_value=MagicMock())
    mocker.patch.object(chat_module, "load_preferences", return_value=None)
    _wire_chat(mocker, chat_module, {"intent": "product_details", "response": "Here you go"})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        await client.post(
            "/chat",
            json={"session_id": "s", "message": "I only buy Anker products"},
            headers={"Authorization": f"Bearer {create_access_token(7)}"},
        )

    schedule.assert_called_once_with(7, "I only buy Anker products", chat_module._llm)


@pytest.mark.anyio
async def test_chat_route_does_not_extract_preferences_when_the_reply_was_a_clarify_placeholder(mocker, chat_test_app):
    from auth import create_access_token

    app, chat_module = chat_test_app
    schedule = mocker.patch.object(chat_module, "schedule_preference_update")
    mocker.patch.object(chat_module, "get_session", return_value=MagicMock())
    mocker.patch.object(chat_module, "load_preferences", return_value=None)
    _wire_chat(mocker, chat_module, {"intent": "clarify", "response": "PLACEHOLDER"})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        await client.post(
            "/chat",
            json={"session_id": "s", "message": "I only buy Anker products"},
            headers={"Authorization": f"Bearer {create_access_token(7)}"},
        )

    schedule.assert_not_called()


@pytest.mark.anyio
async def test_chat_stream_route_extracts_preferences_for_a_logged_in_user(mocker, chat_test_app):
    from auth import create_access_token

    app, chat_module = chat_test_app
    schedule = mocker.patch.object(chat_module, "schedule_preference_update")
    mocker.patch.object(chat_module, "get_session", return_value=MagicMock())
    mocker.patch.object(chat_module, "load_preferences", return_value=None)
    _wire_chat(mocker, chat_module, {"intent": "product_details", "response": "Here you go"})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        await client.post(
            "/chat/stream",
            json={"session_id": "s", "message": "I only buy Anker products"},
            headers={"Authorization": f"Bearer {create_access_token(7)}"},
        )

    schedule.assert_called_once_with(7, "I only buy Anker products", chat_module._llm)
