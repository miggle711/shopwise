import torch

from search import semantic_search


def _es_response(hits):
    return {"hits": {"hits": hits}}


def _hit(score=1.0, **source):
    return {"_score": score, "_source": source}


async def test_cache_hit_skips_es_and_reranker_and_truncates_to_limit(mocker, mock_es, mock_reranker):
    cached_results = [{"id": f"p{i}"} for i in range(10)]
    mocker.patch("cache.get_cached_search", return_value=cached_results)
    set_cached = mocker.patch("cache.set_cached_search")

    results = await semantic_search("cozy blanket", [0.1] * 768, limit=3)

    assert results == cached_results[:3]
    mock_es.search.assert_not_called()
    mock_reranker.predict.assert_not_called()
    set_cached.assert_not_called()


async def test_cache_miss_runs_a_knn_only_query(mocker, mock_es, mock_reranker):
    mocker.patch("cache.get_cached_search", return_value=None)
    mocker.patch("cache.set_cached_search")
    mock_es.search.return_value = _es_response([])
    mock_reranker.predict.return_value = mocker.MagicMock(tolist=lambda: [])

    await semantic_search("cozy blanket", [0.1] * 768, limit=5)

    body = mock_es.search.call_args.kwargs["body"]
    knn = body["query"]["knn"]

    assert knn["field"] == "embedding"
    assert knn["query_vector"] == [0.1] * 768
    assert knn["num_candidates"] == 50
    assert body["size"] == max(20, 5 * 4)
    assert "bool" not in body["query"]  # no keyword (BM25) clause


async def test_knn_num_candidates_grows_with_a_large_limit(mocker, mock_es, mock_reranker):
    mocker.patch("cache.get_cached_search", return_value=None)
    mocker.patch("cache.set_cached_search")
    mock_es.search.return_value = _es_response([])
    mock_reranker.predict.return_value = mocker.MagicMock(tolist=lambda: [])

    await semantic_search("cozy blanket", [0.1] * 768, limit=20)

    body = mock_es.search.call_args.kwargs["body"]
    assert body["size"] == 80
    assert body["query"]["knn"]["num_candidates"] == 80


async def test_no_candidates_returns_empty_without_reranking(mocker, mock_es, mock_reranker):
    mocker.patch("cache.get_cached_search", return_value=None)
    set_cached = mocker.patch("cache.set_cached_search")
    mock_es.search.return_value = _es_response([])

    results = await semantic_search("cozy blanket", [0.1] * 768, limit=5)

    assert results == []
    mock_reranker.predict.assert_not_called()
    set_cached.assert_not_called()


async def test_candidates_are_reranked_sorted_and_capped_to_limit(mocker, mock_es, mock_reranker):
    mocker.patch("cache.get_cached_search", return_value=None)
    set_cached = mocker.patch("cache.set_cached_search")
    mock_es.search.return_value = _es_response([
        _hit(id="low", name="Low match", description="desc", price=10, rating=4.0, reviews=5, category="Books"),
        _hit(id="high", name="High match", description="desc", price=20, rating=4.0, reviews=5, category="Books"),
    ])
    # reranker scores "low" candidate lower than "high", despite ES order being low-first
    mock_reranker.predict.return_value = mocker.MagicMock(tolist=lambda: [0.2, 0.9])

    results = await semantic_search("query", [0.1] * 768, limit=1)

    assert len(results) == 1
    assert results[0]["id"] == "high"
    assert results[0]["similarity"] == 0.9
    assert "description" not in results[0]
    set_cached.assert_called_once()


async def test_reranker_predict_uses_sigmoid_activation(mocker, mock_es, mock_reranker):
    # torch.sigmoid squashes the cross-encoder's raw (unbounded) logits into
    # (0, 1) so "similarity" is a meaningful percentage rather than
    # something like "331%" or "-1036%" (#71).
    mocker.patch("cache.get_cached_search", return_value=None)
    mocker.patch("cache.set_cached_search")
    mock_es.search.return_value = _es_response([
        _hit(id="p1", name="Widget", description="desc", price=10, rating=4.0, reviews=5, category="Books"),
    ])
    mock_reranker.predict.return_value = mocker.MagicMock(tolist=lambda: [0.5])

    await semantic_search("query", [0.1] * 768, limit=1)

    assert mock_reranker.predict.call_args.kwargs["activation_fct"] is torch.sigmoid


async def test_reranker_receives_query_paired_with_name_and_description(mocker, mock_es, mock_reranker):
    mocker.patch("cache.get_cached_search", return_value=None)
    mocker.patch("cache.set_cached_search")
    mock_es.search.return_value = _es_response([
        _hit(id="p1", name="Wireless Headphones", description="Noise cancelling", price=99, rating=4.5, reviews=10, category="Electronics"),
    ])
    mock_reranker.predict.return_value = mocker.MagicMock(tolist=lambda: [0.5])

    await semantic_search("headphones", [0.1] * 768, limit=5)

    pairs = mock_reranker.predict.call_args.args[0]
    assert pairs == [("headphones", "Wireless Headphones. Noise cancelling")]


def _product_hit(i):
    return _hit(id=f"p{i}", name=f"Product {i}", description="d", price=10.0, rating=4.0, reviews=1, category="Electronics")


async def test_cache_stores_the_whole_ranked_list_not_just_the_limit(mocker, mock_es, mock_reranker):
    # Caching only the first `limit` results made a later call with a bigger
    # limit get a cache hit with too few results.
    mocker.patch("cache.get_cached_search", return_value=None)
    set_cached = mocker.patch("cache.set_cached_search")
    mock_es.search.return_value = _es_response([_product_hit(i) for i in range(6)])
    mock_reranker.predict.return_value = mocker.MagicMock(tolist=lambda: [0.1, 0.9, 0.5, 0.3, 0.7, 0.2])

    results = await semantic_search("cozy blanket", [0.1] * 768, limit=2)

    assert [r["id"] for r in results] == ["p1", "p4"]
    stored = set_cached.call_args.args[2]
    assert [r["id"] for r in stored] == ["p1", "p4", "p2", "p3", "p5", "p0"]
    assert all("description" not in r for r in stored)


async def test_cache_lookup_asks_for_the_candidate_pool_this_limit_needs(mocker, mock_es, mock_reranker):
    get_cached = mocker.patch("cache.get_cached_search", return_value=None)
    set_cached = mocker.patch("cache.set_cached_search")
    mock_es.search.return_value = _es_response([_product_hit(i) for i in range(3)])
    mock_reranker.predict.return_value = mocker.MagicMock(tolist=lambda: [0.5, 0.4, 0.3])

    await semantic_search("cozy blanket", [0.1] * 768, limit=8)

    # limit 8 reranks max(20, 8 * 4) = 32 candidates; the entry is stored with that pool size
    assert get_cached.call_args.kwargs["min_pool"] == 32
    assert set_cached.call_args.kwargs["pool"] == 32
