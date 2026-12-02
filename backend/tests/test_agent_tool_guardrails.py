"""Structural guardrails on the tools the agent can call.

These don't test model behaviour (that needs a live model). They pin the parts
that code can guarantee even if the model is manipulated, for example by text
in a product review: it can't choose whose data a tool acts on, and it can
only use the actions listed here.
"""

import inspect

from app.graph import ALL_PRODUCT_TOOLS

IDENTITY_ARGS = {"session_id", "user_id"}

# Adding an action tool should be a conscious decision, so it fails here until
# this set (and the README's description of the assistant) is updated. In
# particular there is deliberately no checkout/place-order tool.
EXPECTED_TOOLS = {
    "semantic_search",
    "query_products",
    "list_categories",
    "search_reviews",
    "get_product",
    "add_to_cart",
    "view_cart",
    "remove_from_cart",
    "update_quantity",
    "view_order_history",
}


def test_agent_tool_set_is_exactly_the_documented_one():
    assert {t.name for t in ALL_PRODUCT_TOOLS} == EXPECTED_TOOLS


def test_model_is_never_shown_identity_arguments():
    """tool.args is the schema the model sees. Identity must not be in it, or
    the model could be talked into acting on someone else's cart."""
    for tool in ALL_PRODUCT_TOOLS:
        assert not IDENTITY_ARGS & set(tool.args), tool.name


def test_tools_that_take_identity_are_marked_so_the_graph_injects_it():
    """The graph only injects session_id and user_id into tools marked
    _needs_session_id. An unmarked tool that takes them would run with no
    identity, and a marked tool that doesn't would receive unexpected args."""
    for tool in ALL_PRODUCT_TOOLS:
        params = set(inspect.signature(tool.coroutine).parameters)
        takes_identity = bool(IDENTITY_ARGS & params)
        assert takes_identity == getattr(tool, "_needs_session_id", False), tool.name
        if takes_identity:
            assert IDENTITY_ARGS <= params, tool.name
