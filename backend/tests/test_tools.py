import json

import pytest


@pytest.fixture
def tools_module(mock_embedding_model):
    """tools.py gets its embedding model via search.get_embedding_model()
    (a lazy singleton), mocked by the mock_embedding_model fixture so
    importing tools.py doesn't try to download/load the real BGE model.
    """
    import tools
    return tools


async def test_query_products_impl_only_includes_provided_filters(mocker, tools_module):
    mock_query = mocker.patch("tools.query_products", return_value=[])

    await tools_module.query_products_impl(category="Electronics", price_max=50)

    filters = mock_query.call_args.args[0]
    assert filters == {"category": "Electronics", "price_max": 50}


async def test_query_products_impl_formats_price_and_rating_as_strings(mocker, tools_module):
    mocker.patch("tools.query_products", return_value=[{
        "id": "p1",
        "name": "Wireless Headphones",
        "price": 99.5,
        "originalprice": 129.995,
        "rating": 4.5,
        "reviews": 10,
        "category_name": "Electronics",
    }])

    result = json.loads(await tools_module.query_products_impl(category="Electronics"))

    product = result["results"][0]
    assert product["price"] == "$99.50"
    assert product["original_price"] == "$130.00"
    assert product["rating"] == "4.5/5"
    assert result["count"] == 1


async def test_query_products_impl_handles_missing_original_price(mocker, tools_module):
    mocker.patch("tools.query_products", return_value=[{
        "id": "p1", "name": "Cable", "price": 9.99, "originalprice": None,
        "rating": 3.0, "reviews": 2, "category_name": "Electronics",
    }])

    result = json.loads(await tools_module.query_products_impl(search="cable"))

    assert result["results"][0]["original_price"] is None


async def test_query_products_impl_empty_results_returns_message(mocker, tools_module):
    mocker.patch("tools.query_products", return_value=[])

    result = json.loads(await tools_module.query_products_impl(search="nonexistent"))

    assert result["results"] == []
    assert "message" in result


async def test_query_products_impl_catches_exceptions(mocker, tools_module):
    mocker.patch("tools.query_products", side_effect=RuntimeError("ES is down"))

    result = json.loads(await tools_module.query_products_impl(search="anything"))

    assert result["results"] == []
    assert result["error"] == "ES is down"


async def test_semantic_search_impl_uses_bge_retrieval_prefix(mocker, tools_module, mock_embedding_model):
    mock_embedding_model.encode.return_value = mocker.MagicMock(tolist=lambda: [0.1] * 768)
    mock_search = mocker.patch("tools.semantic_search", return_value=[])

    await tools_module.semantic_search_impl("cozy winter blanket")

    encode_call = mock_embedding_model.encode.call_args
    assert encode_call.args[0] == "Represent this sentence for searching relevant passages: cozy winter blanket"
    assert encode_call.kwargs["normalize_embeddings"] is True
    # original (unprefixed) query text is passed through to semantic_search
    assert mock_search.call_args.args[0] == "cozy winter blanket"


async def test_semantic_search_impl_defaults_limit_to_5_when_none(mocker, tools_module, mock_embedding_model):
    mock_embedding_model.encode.return_value = mocker.MagicMock(tolist=lambda: [0.1] * 768)
    mock_search = mocker.patch("tools.semantic_search", return_value=[])

    await tools_module.semantic_search_impl("blanket", limit=None)

    assert mock_search.call_args.kwargs["limit"] == 5


async def test_semantic_search_impl_formats_similarity_as_percent(mocker, tools_module, mock_embedding_model):
    mock_embedding_model.encode.return_value = mocker.MagicMock(tolist=lambda: [0.1] * 768)
    mocker.patch("tools.semantic_search", return_value=[{
        "id": "p1", "name": "Blanket", "price": 29.99, "originalprice": None,
        "rating": 4.2, "reviews": 8, "category_name": "Home", "similarity": 0.873,
    }])

    result = json.loads(await tools_module.semantic_search_impl("cozy blanket"))

    assert result["results"][0]["similarity"] == "87%"


async def test_semantic_search_impl_catches_exceptions(mocker, tools_module, mock_embedding_model):
    mock_embedding_model.encode.side_effect = RuntimeError("model error")

    result = json.loads(await tools_module.semantic_search_impl("blanket"))

    assert result["results"] == []
    assert result["error"] == "model error"


async def test_search_reviews_impl_uses_bge_retrieval_prefix(mocker, tools_module, mock_embedding_model):
    mock_embedding_model.encode.return_value = mocker.MagicMock(tolist=lambda: [0.1] * 768)
    mock_search = mocker.patch("tools.semantic_search_reviews", return_value=[])

    await tools_module.search_reviews_impl("battery life complaints")

    encode_call = mock_embedding_model.encode.call_args
    assert encode_call.args[0] == "Represent this sentence for searching relevant passages: battery life complaints"
    assert encode_call.kwargs["normalize_embeddings"] is True
    assert mock_search.call_args.args[0] == "battery life complaints"


async def test_search_reviews_impl_defaults_limit_to_5_when_none(mocker, tools_module, mock_embedding_model):
    mock_embedding_model.encode.return_value = mocker.MagicMock(tolist=lambda: [0.1] * 768)
    mock_search = mocker.patch("tools.semantic_search_reviews", return_value=[])

    await tools_module.search_reviews_impl("battery life", limit=None)

    assert mock_search.call_args.kwargs["limit"] == 5


async def test_search_reviews_impl_formats_similarity_as_percent(mocker, tools_module, mock_embedding_model):
    mock_embedding_model.encode.return_value = mocker.MagicMock(tolist=lambda: [0.1] * 768)
    mocker.patch("tools.semantic_search_reviews", return_value=[{
        "product_id": "p1", "product_name": "Widget", "rating": 4.5, "title": "Great battery",
        "text": "Lasts all day", "similarity": 0.873,
    }])

    result = json.loads(await tools_module.search_reviews_impl("battery life"))

    assert result["results"][0]["similarity"] == "87%"
    assert result["results"][0]["product_name"] == "Widget"


async def test_search_reviews_impl_empty_results_returns_message(mocker, tools_module, mock_embedding_model):
    mock_embedding_model.encode.return_value = mocker.MagicMock(tolist=lambda: [0.1] * 768)
    mocker.patch("tools.semantic_search_reviews", return_value=[])

    result = json.loads(await tools_module.search_reviews_impl("nonexistent"))

    assert result["results"] == []
    assert "message" in result


async def test_search_reviews_impl_catches_exceptions(mocker, tools_module, mock_embedding_model):
    mock_embedding_model.encode.side_effect = RuntimeError("model error")

    result = json.loads(await tools_module.search_reviews_impl("battery life"))

    assert result["results"] == []
    assert result["error"] == "model error"


async def test_list_categories_impl_returns_name_and_icon_only(mocker, tools_module):
    mocker.patch("tools.get_categories", return_value=[
        {"name": "Electronics", "icon": "📦", "extra_field": "ignored"},
    ])

    result = json.loads(await tools_module.list_categories_impl())

    assert result["categories"] == [{"name": "Electronics", "icon": "📦"}]


async def test_list_categories_impl_catches_exceptions(mocker, tools_module):
    mocker.patch("tools.get_categories", side_effect=RuntimeError("ES is down"))

    result = json.loads(await tools_module.list_categories_impl())

    assert result["categories"] == []
    assert result["error"] == "ES is down"


def test_product_tools_have_expected_names(tools_module):
    names = {t.name for t in tools_module.PRODUCT_TOOLS}
    assert names == {"semantic_search", "query_products", "list_categories", "search_reviews"}


def _seeded_category_names():
    """CATEGORY_DISPLAY's values from scripts/seed_postgres.py, read from the
    source so the test doesn't import the script's heavy dependencies."""
    import ast
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "seed_postgres.py")
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "CATEGORY_DISPLAY":
            return sorted(ast.literal_eval(node.value).values())
    raise AssertionError("CATEGORY_DISPLAY not found in seed_postgres.py")


def test_category_names_match_what_the_seed_script_writes(tools_module):
    assert sorted(tools_module.CATEGORY_NAMES) == _seeded_category_names()


def test_the_model_is_shown_the_category_names(tools_module):
    """The model can't guess "Home & Kitchen" reliably, so the schema it is given
    lists the names (on a local 8B model this took golden filter accuracy from
    1/13 to 9/13)."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    tool = next(t for t in tools_module.PRODUCT_TOOLS if t.name == "query_products")
    category = convert_to_openai_tool(tool)["function"]["parameters"]["properties"]["category"]

    listed = next(option["enum"] for option in category["anyOf"] if "enum" in option)
    assert listed == tools_module.CATEGORY_NAMES
    assert all(name in category["description"] for name in tools_module.CATEGORY_NAMES)


async def test_a_category_outside_the_list_is_still_searched_not_rejected(mocker, tools_module):
    """Only the schema lists the names. The graph doesn't catch a tool's
    validation error, so a hard enum would break the turn."""
    mocker.patch("tools.query_products", mocker.AsyncMock(return_value=[]))
    tool = next(t for t in tools_module.PRODUCT_TOOLS if t.name == "query_products")

    result = json.loads(await tool.ainvoke({"category": "Gardening"}))

    assert "error" not in result
