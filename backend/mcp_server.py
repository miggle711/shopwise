"""MCP server exposing Shopwise's read-only catalog tools over stdio.

Any MCP client (Claude Desktop, the MCP Inspector, ...) can search the catalog
and read reviews. It serves the same tool objects the agent uses, so names,
descriptions, input schemas and results match what the agent sees.

    cd backend && python mcp_server.py

It needs the stack running (Elasticsearch and Redis for search, Postgres for
get_product) and requirements-mcp.txt installed. It never writes: cart and
order tools are deliberately not exposed, because they act on a user's data
and an MCP client has no login.
"""
import asyncio
import json
import logging
import os
import sys

# app.config requires these although this server never calls Gemini or signs a
# token. Real values in the environment still win.
os.environ.setdefault("GOOGLE_API_KEY", "unused-by-the-mcp-server")
os.environ.setdefault("JWT_SECRET_KEY", "unused-by-the-mcp-server")

from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from mcp import types  # noqa: E402
from mcp.server import Server, ServerRequestContext  # noqa: E402
from mcp.server.stdio import stdio_server  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from cart_tools import CART_TOOLS  # noqa: E402
from tools import PRODUCT_TOOLS  # noqa: E402

logger = logging.getLogger("shopwise.mcp")

# An explicit allow-list, not "every tool without session_id": a new tool has to
# be added here on purpose before an MCP client can call it.
EXPOSED_TOOL_NAMES = (
    "semantic_search",
    "query_products",
    "search_reviews",
    "list_categories",
    "get_product",
)


def exposed_tools():
    by_name = {t.name: t for t in [*PRODUCT_TOOLS, *CART_TOOLS]}
    tools = [by_name[name] for name in EXPOSED_TOOL_NAMES]
    for tool in tools:
        if getattr(tool, "_needs_session_id", False):
            raise RuntimeError(f"{tool.name} acts on a user's data and can't be exposed over MCP")
    return tools


_TOOLS = {t.name: t for t in exposed_tools()}


def _input_schema(tool) -> dict:
    # The schema the model is given for this tool, not a copy that can drift.
    return convert_to_openai_tool(tool)["function"]["parameters"]


def _is_error_payload(text: str) -> bool:
    # The tools report failures as {"error": ...} in a normal result. Flag
    # those as MCP errors so clients show them as failures; the text is kept.
    try:
        payload = json.loads(text)
    except ValueError:
        return False
    return isinstance(payload, dict) and "error" in payload


def _result(text: str, *, is_error: bool) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=is_error)


async def list_tools(ctx: ServerRequestContext, params: types.PaginatedRequestParams | None) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            types.Tool(name=t.name, description=t.description, input_schema=_input_schema(t))
            for t in _TOOLS.values()
        ]
    )


async def call_tool(ctx: ServerRequestContext, params: types.CallToolRequestParams) -> types.CallToolResult:
    tool = _TOOLS.get(params.name)
    if tool is None:
        return _result(f"Unknown tool: {params.name}", is_error=True)

    try:
        output = await tool.ainvoke(params.arguments or {})
    except ValidationError as e:  # the client sent arguments the tool's schema rejects
        logger.warning("Invalid arguments for %s: %s", params.name, e.errors(include_url=False))
        return _result(f"Invalid arguments for {params.name}: {e}", is_error=True)
    except Exception as e:  # a bug in the tool itself
        logger.exception("Tool %s failed", params.name)
        return _result(f"{params.name} failed: {e}", is_error=True)

    text = output if isinstance(output, str) else json.dumps(output)
    return _result(text, is_error=_is_error_payload(text))


def build_server() -> Server:
    return Server(
        "shopwise-catalog",
        instructions="Read-only access to the Shopwise product catalog and its customer reviews.",
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def serve() -> None:
    server = build_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    # stdout carries the protocol, so every log line goes to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    asyncio.run(serve())


if __name__ == "__main__":
    main()
