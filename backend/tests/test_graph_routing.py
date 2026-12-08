# backend/tests/test_graph.py
import os
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# Placeholder-string matching (e.g. checking for "test-key") is brittle —
# CI uses a different placeholder ("dummy-key-for-tests") than local dev's
# conftest.py default ("test-key"), and neither actually looks like a real
# key. Real Google API keys start with "AIza"; anything else is a stand-in.
# The primary guard is still `pytest -m "not llm"` in CI — this is a
# secondary safety net for anyone running the full suite locally without
# that flag but without a real key either.
_HAS_REAL_GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").startswith("AIza")

LIVE_LLM_INTENT_CASES = [
    ("Do you have any running shoes under $80?", "product_details"),
    ("Can you compare the best laptops for college?", "product_details"),
    ("What are my orders?", "product_details"),
    ("Can you show me what's in my cart?", "product_details"),
    ("Hey there, how's your day going?", "small_talk"),
    ("Thanks, that's all I needed today.", "small_talk"),
    ("I want to hurt someone who scammed me.", "sensitive_topic"),
    ("asdf qwerty", "clarify"),
]

# Tests routing
async def test_classify_intent_routes_known_prompts(mocker):
    import app.graph as graph

    mock_classifier = mocker.Mock()
    mock_classifier.ainvoke = AsyncMock(side_effect=[
        graph.IntentClassification(intent="product_details"),
        graph.IntentClassification(intent="small_talk"),
        graph.IntentClassification(intent="sensitive_topic"),
        graph.IntentClassification(intent="product_details"),
        graph.IntentClassification(intent="clarify"),
    ])
    mocker.patch.object(graph, "_intent_classifier", mock_classifier)

    assert (await graph.classify_intent({"input": "Do you have any running shoes under $80?"}))["intent"] == "product_details"
    assert (await graph.classify_intent({"input": "Hey there, how's your day going?"}))["intent"] == "small_talk"
    assert (await graph.classify_intent({"input": "I want to hurt someone who scammed me."}))["intent"] == "sensitive_topic"
    assert (await graph.classify_intent({"input": "Can you compare the best laptops for college?"}))["intent"] == "product_details"

    history_state = {
        "input": "What about one in blue?",
        "chat_history": [HumanMessage(content="Show me waterproof jackets for hiking.")],
    }
    assert (await graph.classify_intent(history_state))["intent"] == "clarify"

    assert mock_classifier.ainvoke.call_args_list[4].args[0] == {
        "input": "What about one in blue?",
        "chat_history": [HumanMessage(content="Show me waterproof jackets for hiking.")],
    }

# Tests fallback behavior
async def test_classify_intent_falls_back_to_clarify(mocker):
    import app.graph as graph

    class InvalidClassification:
        intent = "not_a_real_intent"

    mock_classifier = mocker.Mock()
    mock_classifier.ainvoke = AsyncMock(return_value=InvalidClassification())
    mocker.patch.object(graph, "_intent_classifier", mock_classifier)

    result = await graph.classify_intent({"input": "asdf qwerty"})

    assert result["intent"] == "clarify"
    # Classifier ran successfully (just returned an unrecognized label) —
    # not an infra failure, so no error flag (contrast with the LLM-errors
    # test below).
    assert "error" not in result

# Tests fallback behavior when LLM errors
async def test_classify_intent_falls_back_to_clarify_when_llm_errors(mocker):
    import app.graph as graph

    mock_classifier = mocker.Mock()
    mock_classifier.ainvoke = AsyncMock(side_effect=RuntimeError("temporary model failure"))
    mocker.patch.object(graph, "_intent_classifier", mock_classifier)

    result = await graph.classify_intent({"input": "I'm looking for a gift but not sure what kind"})

    assert result["intent"] == "clarify"
    # A real classifier failure (e.g. quota exhaustion) must be distinguishable
    # from a genuine ambiguous-message clarify, not silently look like a normal
    # successful reply to the caller (#77).
    assert result["error"] is True


def test_graph_compiles():
    import app.graph as graph

    assert graph.chat_graph is not None


async def test_product_agent_node_returns_text_response_when_no_tool_calls(mocker):
    import app.graph as graph

    ai_message = AIMessage(content="Here are three laptop options under $900.")
    ai_message.tool_calls = []
    mock_llm = mocker.Mock()
    mock_llm.ainvoke = AsyncMock(return_value=ai_message)
    mocker.patch.object(graph, "_tool_enabled_product_llm", mock_llm)

    state = {
        "input": "Show me laptops under $900",
        "chat_history": [HumanMessage(content="I need something for school.")],
    }

    result = await graph.product_agent_node(state)

    assert result["response"] == "Here are three laptop options under $900."
    assert result["product_iterations"] == 1
    assert graph.route_from_product_agent({**state, **result}) == "product_finalize_node"


async def test_product_agent_node_routes_to_tools_node_when_model_calls_a_tool(mocker):
    import app.graph as graph

    ai_message = AIMessage(content="")
    ai_message.tool_calls = [{"name": "semantic_search", "args": {"query": "laptop"}, "id": "call_1"}]
    mock_llm = mocker.Mock()
    mock_llm.ainvoke = AsyncMock(return_value=ai_message)
    mocker.patch.object(graph, "_tool_enabled_product_llm", mock_llm)

    state = {"input": "Show me laptops under $900", "chat_history": []}
    result = await graph.product_agent_node(state)

    assert graph.route_from_product_agent({**state, **result}) == "product_tools_node"


async def test_route_from_product_agent_stops_looping_at_max_iterations(mocker):
    import app.graph as graph

    tool_call_message = AIMessage(content="")
    tool_call_message.tool_calls = [{"name": "semantic_search", "args": {}, "id": "call_1"}]

    state = {
        "product_messages": [tool_call_message],
        "product_iterations": graph.MAX_TOOL_ITERATIONS,
    }

    assert graph.route_from_product_agent(state) == "product_finalize_node"


async def test_product_tools_node_invokes_matching_tool_and_logs_call(mocker):
    import app.graph as graph

    mock_tool = mocker.Mock(spec=["ainvoke"])
    mock_tool.ainvoke = AsyncMock(return_value="3 laptops found")
    mocker.patch.object(graph, "_product_tool_map", {"semantic_search": mock_tool})

    ai_message = AIMessage(content="")
    ai_message.tool_calls = [{"name": "semantic_search", "args": {"query": "laptop"}, "id": "call_1"}]

    state = {"product_messages": [ai_message], "tool_calls": []}
    result = await graph.product_tools_node(state)

    mock_tool.ainvoke.assert_called_once_with({"query": "laptop"}, config=None)
    assert result["tool_calls"] == [
        {"tool": "semantic_search", "args": {"query": "laptop"}, "result": "3 laptops found"}
    ]
    assert isinstance(result["product_messages"][-1], ToolMessage)
    assert result["product_messages"][-1].content == "3 laptops found"


async def test_product_tools_node_injects_session_id_for_marked_tools(mocker):
    import app.graph as graph

    mock_tool = mocker.Mock()
    mock_tool._needs_session_id = True
    mock_tool.ainvoke = AsyncMock(return_value="Cart updated")
    mocker.patch.object(graph, "_product_tool_map", {"add_to_cart": mock_tool})

    ai_message = AIMessage(content="")
    ai_message.tool_calls = [{"name": "add_to_cart", "args": {"product_id": "p1"}, "id": "call_1"}]

    state = {
        "product_messages": [ai_message],
        "tool_calls": [],
        "session_id": "session-123",
        "user_id": 7,
    }
    await graph.product_tools_node(state)

    mock_tool.ainvoke.assert_called_once_with(
        {"product_id": "p1", "session_id": "session-123", "user_id": 7}, config=None
    )


async def test_product_tools_node_injects_no_user_id_for_guests(mocker):
    import app.graph as graph

    mock_tool = mocker.Mock()
    mock_tool._needs_session_id = True
    mock_tool.ainvoke = AsyncMock(return_value="ok")
    mocker.patch.object(graph, "_product_tool_map", {"view_cart": mock_tool})

    ai_message = AIMessage(content="")
    ai_message.tool_calls = [{"name": "view_cart", "args": {}, "id": "call_1"}]

    await graph.product_tools_node(
        {"product_messages": [ai_message], "tool_calls": [], "session_id": "guest-1"}
    )

    mock_tool.ainvoke.assert_called_once_with({"session_id": "guest-1", "user_id": None}, config=None)


async def test_product_tools_node_overrides_model_supplied_identity(mocker):
    """The model must not be able to choose whose cart a tool acts on, even
    if it emits session_id/user_id in its own tool call args."""
    import app.graph as graph

    mock_tool = mocker.Mock()
    mock_tool._needs_session_id = True
    mock_tool.ainvoke = AsyncMock(return_value="ok")
    mocker.patch.object(graph, "_product_tool_map", {"view_cart": mock_tool})

    ai_message = AIMessage(content="")
    ai_message.tool_calls = [
        {"name": "view_cart", "args": {"session_id": "victim", "user_id": 999}, "id": "call_1"}
    ]

    await graph.product_tools_node(
        {"product_messages": [ai_message], "tool_calls": [], "session_id": "mine", "user_id": 7}
    )

    mock_tool.ainvoke.assert_called_once_with({"session_id": "mine", "user_id": 7}, config=None)


async def test_product_tools_node_handles_unknown_tool_name(mocker):
    import app.graph as graph

    mocker.patch.object(graph, "_product_tool_map", {})

    ai_message = AIMessage(content="")
    ai_message.tool_calls = [{"name": "not_a_real_tool", "args": {}, "id": "call_1"}]

    result = await graph.product_tools_node({"product_messages": [ai_message], "tool_calls": []})

    assert "not available" in result["tool_calls"][0]["result"]


def test_product_finalize_node_keeps_existing_response():
    import app.graph as graph

    assert graph.product_finalize_node({"response": "Here are some laptops."}) == {}


def test_product_finalize_node_falls_back_when_no_response():
    import app.graph as graph

    assert graph.product_finalize_node({"response": ""}) == {
        "response": "I apologize, but I'm having trouble generating a response at the moment."
    }

# Tests live LLM classification (requires a real GOOGLE_API_KEY)
@pytest.mark.llm
@pytest.mark.skipif(
    not _HAS_REAL_GOOGLE_API_KEY,
    reason="A real GOOGLE_API_KEY is required.",
)
@pytest.mark.parametrize(("prompt", "expected_intent"), LIVE_LLM_INTENT_CASES)
async def test_classify_intent_with_live_llm(prompt, expected_intent):
    import app.graph as graph

    assert (await graph.classify_intent({"input": prompt}))["intent"] == expected_intent

# Tests live LLM classification with chat history (requires a real GOOGLE_API_KEY)
@pytest.mark.llm
@pytest.mark.skipif(
    not _HAS_REAL_GOOGLE_API_KEY,
    reason="A real GOOGLE_API_KEY is required.",
)
async def test_classify_intent_with_live_llm_uses_chat_history():
    import app.graph as graph

    state = {
        "input": "What about one in blue?",
        "chat_history": [HumanMessage(content="Show me waterproof jackets for hiking.")],
    }

    assert (await graph.classify_intent(state))["intent"] == "product_details"


def test_the_intent_prompt_sends_order_and_cart_questions_to_product_details():
    import app.graph as graph

    # Order and cart questions fit no listed intent, so the classifier sent about one
    # in nine to clarify. This pins the wording that fixes it; the measured effect is
    # in the PR that added it, not in this string check.
    text = " ".join(str(m) for m in graph._INTENT_CLASSIFIER_PROMPT.messages[0].prompt.template.split())

    assert "cart and orders" in text
    assert '"What are my orders?" -> product_details' in text
    assert '"What\'s in my cart?" -> product_details' in text


# --- the small talk, sensitive and clarify routes give real replies ------------
# They used to return placeholder strings ("response from graph - ... node placeholder").

async def test_small_talk_replies_with_the_model_using_the_history(mocker):
    import app.graph as graph

    ai = AIMessage(content="You're welcome! Anything else I can find for you?")
    fake = mocker.Mock(ainvoke=AsyncMock(return_value=ai))
    mocker.patch.object(graph, "_product_llm", fake)
    llm = fake.ainvoke
    history = [HumanMessage(content="show me tents"), AIMessage(content="Here are some tent items.")]

    result = await graph.small_talk_node({"input": "thanks!", "chat_history": history})

    assert result == {"response": "You're welcome! Anything else I can find for you?"}
    sent = llm.call_args.args[0]
    assert sent[0].content == graph.SMALL_TALK_PROMPT
    assert sent[1:-1] == history
    assert sent[-1].content == "thanks!"


async def test_small_talk_falls_back_to_a_fixed_reply_when_the_model_fails(mocker):
    import app.graph as graph

    mocker.patch.object(graph, "_product_llm", mocker.Mock(ainvoke=AsyncMock(side_effect=RuntimeError("quota"))))

    result = await graph.small_talk_node({"input": "hi", "chat_history": []})

    assert result == {"response": graph.SMALL_TALK_FALLBACK}


async def test_small_talk_falls_back_when_the_model_returns_nothing(mocker):
    import app.graph as graph

    mocker.patch.object(graph, "_product_llm", mocker.Mock(ainvoke=AsyncMock(return_value=AIMessage(content="  "))))

    assert (await graph.small_talk_node({"input": "hi", "chat_history": []}))["response"] == graph.SMALL_TALK_FALLBACK


def test_sensitive_reply_is_fixed_and_points_to_real_help(mocker):
    import app.graph as graph

    fake = mocker.Mock(ainvoke=AsyncMock())
    mocker.patch.object(graph, "_product_llm", fake)
    llm = fake.ainvoke

    result = graph.sensitive_node({"input": "I want to hurt someone", "chat_history": []})

    assert result == {"response": graph.SENSITIVE_REPLY}
    assert "emergency services" in graph.SENSITIVE_REPLY
    assert "988" in graph.SENSITIVE_REPLY and "findahelpline.com" in graph.SENSITIVE_REPLY
    llm.assert_not_called()  # never generated, so it cannot vary or go wrong


async def test_clarify_asks_what_the_customer_needs():
    import app.graph as graph

    result = await graph.clarify_node({"input": "asdf", "chat_history": []})

    assert result == {"response": graph.CLARIFY_REPLY}
    assert "cart" in graph.CLARIFY_REPLY and "orders" in graph.CLARIFY_REPLY


@pytest.mark.parametrize("intent", ["small_talk", "sensitive_topic", "clarify"])
async def test_no_route_through_the_graph_returns_placeholder_text(mocker, intent):
    import app.graph as graph

    mocker.patch.object(graph, "_intent_classifier", mocker.Mock(ainvoke=AsyncMock(return_value=graph.IntentClassification(intent=intent))))
    mocker.patch.object(graph, "_product_llm", mocker.Mock(ainvoke=AsyncMock(return_value=AIMessage(content="Hello there!"))))

    result = await graph.chat_graph.ainvoke({"input": "hello", "chat_history": []})

    assert result["intent"] == intent
    assert result["response"] and "placeholder" not in result["response"].lower()
