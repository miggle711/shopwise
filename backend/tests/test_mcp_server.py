"""Tests for the MCP server (backend/mcp_server.py).

mcp is only in requirements-mcp.txt, so this module is skipped where it isn't
installed (the main backend job). CI's mcp job runs it.
"""

import asyncio
import json
import os
import sys
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("mcp")

import pytest_asyncio  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from mcp import ClientSession, types  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402
from sqlalchemy import event  # noqa: E402
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # noqa: E402

import cart_tools  # noqa: E402
import mcp_server  # noqa: E402
from db import Base  # noqa: E402
from models_db import Product  # noqa: E402
from tools import PRODUCT_TOOLS  # noqa: E402

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXPECTED_TOOLS = {"semantic_search", "query_products", "search_reviews", "list_categories", "get_product"}


async def _call(name, arguments=None):
    return await mcp_server.call_tool(
        None, types.CallToolRequestParams(name=name, arguments=arguments or {})
    )


def _agent_tool(name):
    return next(t for t in [*PRODUCT_TOOLS, *cart_tools.CART_TOOLS] if t.name == name)


def _product_row(**overrides):
    row = {
        "id": "p1",
        "name": "Widget",
        "price": 9.99,
        "originalprice": None,
        "rating": 4.5,
        "reviews": 10,
        "category_name": "Electronics",
    }
    row.update(overrides)
    return row


@pytest_asyncio.fixture
async def product_db(mocker):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fk(dbapi_connection, connection_record):
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    mocker.patch("cart_tools.get_session", side_effect=session_factory)

    async with session_factory() as s:
        s.add(Product(id="p1", name="Widget", category="Electronics", price=9.99))
        await s.commit()

    yield
    await engine.dispose()


async def test_exposes_exactly_the_read_only_catalog_tools():
    listing = await mcp_server.list_tools(None, None)

    assert {t.name for t in listing.tools} == EXPECTED_TOOLS


async def test_no_exposed_tool_acts_on_a_user():
    """Cart and order tools need an identity, which an MCP client doesn't have."""
    import inspect

    for tool in mcp_server.exposed_tools():
        params = set(inspect.signature(tool.coroutine).parameters)
        assert not {"session_id", "user_id"} & params, tool.name
        assert not getattr(tool, "_needs_session_id", False), tool.name

    for name in ("add_to_cart", "view_cart", "remove_from_cart", "update_quantity", "view_order_history"):
        result = await _call(name)
        assert result.is_error
        assert "Unknown tool" in result.content[0].text


async def test_tool_listing_matches_what_the_agent_is_given():
    listing = await mcp_server.list_tools(None, None)

    for tool in listing.tools:
        agent_tool = _agent_tool(tool.name)
        assert tool.description == agent_tool.description
        assert tool.input_schema == convert_to_openai_tool(agent_tool)["function"]["parameters"]
        assert tool.input_schema["type"] == "object"


async def test_a_call_returns_the_same_text_as_the_agent_path(mocker):
    mocker.patch("tools.query_products", AsyncMock(return_value=[_product_row()]))
    args = {"category": "Electronics", "price_max": 20}

    result = await _call("query_products", args)

    assert not result.is_error
    assert result.content[0].text == await _agent_tool("query_products").ainvoke(args)
    assert json.loads(result.content[0].text)["count"] == 1


async def test_get_product_returns_the_same_text_as_the_agent_path(product_db):
    result = await _call("get_product", {"product_id": "p1"})

    assert not result.is_error
    assert result.content[0].text == await cart_tools.get_product_impl(product_id="p1")


async def test_a_tool_failure_is_flagged_but_keeps_the_original_text(mocker):
    mocker.patch("tools.query_products", AsyncMock(side_effect=RuntimeError("elasticsearch is down")))

    result = await _call("query_products", {"category": "Electronics"})

    assert result.is_error
    assert json.loads(result.content[0].text)["error"] == "elasticsearch is down"


async def test_an_empty_result_is_not_an_error(mocker):
    mocker.patch("tools.query_products", AsyncMock(return_value=[]))

    result = await _call("query_products", {"category": "Electronics"})

    assert not result.is_error
    assert json.loads(result.content[0].text)["message"] == "No products found matching the criteria"


async def test_a_missing_product_is_flagged_as_an_error(product_db):
    result = await _call("get_product", {"product_id": "does-not-exist"})

    assert result.is_error
    assert json.loads(result.content[0].text) == {"error": "Product not found"}


async def test_unknown_tool_is_an_error():
    result = await _call("not_a_tool")

    assert result.is_error
    assert result.content[0].text == "Unknown tool: not_a_tool"


async def test_invalid_arguments_are_an_error_not_a_crash():
    result = await _call("semantic_search", {})  # query is required

    assert result.is_error
    assert "Invalid arguments for semantic_search" in result.content[0].text


async def test_over_stdio_lists_the_tools_and_reports_an_unreachable_backend():
    """The real thing: launch the server as a subprocess and talk MCP to it,
    with Elasticsearch pointed at a port nothing listens on."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["mcp_server.py"],
        cwd=BACKEND_DIR,
        env={**os.environ, "ELASTICSEARCH_URL": "http://127.0.0.1:9", "REDIS_URL": "redis://127.0.0.1:9"},
    )

    async def session_flow():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listing = await session.list_tools()
                categories = await session.call_tool("list_categories", {})
                return listing, categories

    listing, categories = await asyncio.wait_for(session_flow(), timeout=60)

    assert {t.name for t in listing.tools} == EXPECTED_TOOLS
    assert categories.is_error
    assert "error" in json.loads(categories.content[0].text)
