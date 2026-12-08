"""Search-cache behaviour and retrieval quality against the seeded stack.
Usage (inside the backend image, this dir mounted at /exp): python /exp/retrieval_and_cache.py cache|retrieval|retrieval2"""
import asyncio, json, random, re, sys
sys.path.insert(0, "/app")
import cache, search  # noqa: E402
from search import ES_INDEX, get_es, get_embedding_model, semantic_search  # noqa: E402

OUT = "/exp/out"
PREFIX = "Represent this sentence for searching relevant passages: "


def embed(q):
    return get_embedding_model().encode(PREFIX + q, normalize_embeddings=True).tolist()


def hits():
    return search.search_cache_hits._value.get()


async def flush():
    r = cache._get_redis_binary()
    for pat in (cache.CACHE_PREFIX + "*", cache.REVIEW_CACHE_PREFIX + "*"):
        keys = [k async for k in r.scan_iter(match=pat)]
        if keys:
            await r.delete(*keys)


async def run(q, limit=5, use_cache=True):
    real_get, real_set = cache.get_cached_search, cache.set_cached_search
    if not use_cache:
        async def no_get(e): return None
        async def no_set(*a, **k): return None
        cache.get_cached_search, cache.set_cached_search = no_get, no_set
    try:
        h0 = hits()
        res = await semantic_search(q, embed(q), limit=limit)
        return res, hits() > h0
    finally:
        cache.get_cached_search, cache.set_cached_search = real_get, real_set


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))


PARAPHRASE = [
    ("gift for a musician who does home recording", "present for someone who records music at home"),
    ("something to keep my dog entertained", "toys to keep my dog busy"),
    ("waterproof speaker for the beach", "a beach-friendly water resistant speaker"),
    ("something to help me sleep better", "help me sleep better"),
]
DIFFERENT = [
    ("tent for 2 people", "tent for 6 people"),
    ("cheap headphones", "expensive headphones"),
    ("gift for a runner", "gift for a cyclist"),
    ("toys for a toddler", "toys for a teenager"),
    ("kitchen knife for left handed", "kitchen knife for right handed"),
    ("waterproof speaker for the beach", "waterproof speaker for the shower"),
]


async def cache_tests():
    await cache.init_cache_index()
    out = {"limit_truncation": None, "pairs": []}
    await flush()
    q = "gift for a musician who does home recording"
    a, _ = await run(q, limit=3)
    b, hit = await run(q, limit=5)
    out["limit_truncation"] = {"first_limit": 3, "second_limit": 5, "second_was_cache_hit": hit,
                               "second_returned": len(b), "uncached_would_return": len((await run(q, 5, False))[0])}
    for kind, pairs in (("paraphrase", PARAPHRASE), ("different", DIFFERENT)):
        for q1, q2 in pairs:
            await flush()
            await run(q1)
            got, hit = await run(q2)
            truth, _ = await run(q2, use_cache=False)
            g, t = [r["id"] for r in got], [r["id"] for r in truth]
            out["pairs"].append({"kind": kind, "q1": q1, "q2": q2,
                                 "cosine": round(cos(embed(q1), embed(q2)), 3), "cache_hit": hit,
                                 "top5_overlap_with_uncached": len(set(g) & set(t)), "same_order": g == t})
    await flush()
    return out


def sem_queries():
    d = json.load(open("/app/golden_dataset.json"))
    d = d["items"] if isinstance(d, dict) else d
    return [(i["id"], i["input"]) for i in d if i["type"] == "semantic"]


def src_row(h):
    s = h["_source"]
    return {"id": s["id"], "name": s["name"], "description": (s.get("description") or "")[:240],
            "category": s["category"]}


async def variants(q):
    es = get_es()
    emb = embed(q)
    mm = {"multi_match": {"query": q, "fields": ["name^2", "description"]}}
    knn = {"knn": {"field": "embedding", "query_vector": emb, "num_candidates": 50}}
    async def go(body):
        r = await es.search(index=ES_INDEX, body=body)
        return [src_row(h) for h in r["hits"]["hits"]]
    res = {}
    res["bm25"] = (await go({"size": 5, "query": mm}))
    res["knn"] = (await go({"size": 5, "query": knn}))
    hyb = {"size": 20, "query": {"bool": {"should": [
        {"multi_match": {**mm["multi_match"], "boost": 0.5}},
        {"knn": {**knn["knn"], "boost": 4.0}}]}}}
    h20 = await go(hyb)
    res["hybrid"] = h20[:5]
    rr, _ = await run(q, 5, use_cache=False)
    ids = [r["id"] for r in rr]
    by = {r["id"]: r for r in h20}
    res["hybrid_rerank"] = [by[i] for i in ids if i in by]
    return res


async def judge(llm, q, pool):
    items = "\n".join(f'{p["id"]} | {p["category"]} | {p["name"]} | {p["description"]}' for p in pool)
    prompt = (
        "You grade product search results for a shopper's request.\n"
        f'Request: "{q}"\n\nProducts (id | category | name | description):\n{items}\n\n'
        "Grade each product: 2 = clearly a good answer for this request, 1 = plausible but weak or only loosely related, "
        "0 = not relevant. Judge only from the request and the product text. "
        'Reply with a JSON object mapping every id to its grade, nothing else, e.g. {"123": 2}.')
    for attempt in range(6):
        try:
            msg = await llm.ainvoke(prompt)
            text = msg.content if isinstance(msg.content, str) else "".join(
                c if isinstance(c, str) else c.get("text", "") for c in msg.content)
            m = re.search(r"\{.*\}", text, re.S)
            grades = json.loads(m.group(0))
            return {str(k): int(v) for k, v in grades.items()}
        except Exception as e:  # noqa: BLE001
            print("judge retry", attempt, str(e)[:120], flush=True)
            await asyncio.sleep(60)
    raise RuntimeError("judge failed")


async def retrieval_test():
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    rows = []
    for qid, q in sem_queries():
        v = await variants(q)
        pool = {}
        for lst in v.values():
            for p in lst:
                pool[str(p["id"])] = p
        plist = list(pool.values())
        random.Random(qid).shuffle(plist)
        grades = await judge(llm, q, plist)
        rows.append({"id": qid, "query": q, "variants": {k: [str(p["id"]) for p in lst] for k, lst in v.items()},
                     "names": {str(p["id"]): p["name"] for p in plist}, "grades": grades})
        print("judged", qid, len(plist), flush=True)
        await asyncio.sleep(4)
    return rows


KEYWORD_IDS = {"golden_010","golden_011","golden_035","golden_036","golden_037","golden_038","golden_039",
               "golden_040","golden_041","golden_042","golden_071","golden_072","golden_073","golden_074"}


def all_queries():
    d = json.load(open("/app/golden_dataset.json"))
    d = d["items"] if isinstance(d, dict) else d
    out = [(i["id"], i["input"], "semantic") for i in d if i["type"] == "semantic"]
    out += [(i["id"], i["input"], "named") for i in d if i["id"] in KEYWORD_IDS]
    return out


def full_row(h):
    s = h["_source"]
    return {"id": s["id"], "name": s["name"], "description": s.get("description") or "", "category": s["category"]}


def rerank(q, cands, k=5):
    import torch
    pairs = [(q, f"{c['name']}. {c['description']}") for c in cands]
    sc = search.get_reranker().predict(pairs, activation_fct=torch.sigmoid).tolist()
    order = sorted(zip(sc, cands), key=lambda x: -x[0])
    return [c for _, c in order[:k]]


def minmax(hits):
    sc = [h["_score"] for h in hits]
    lo, hi = min(sc), max(sc)
    return {h["_source"]["id"]: ((h["_score"] - lo) / (hi - lo) if hi > lo else 1.0) for h in hits}


async def variants2(q):
    es = get_es()
    emb = embed(q)
    mm = {"multi_match": {"query": q, "fields": ["name^2", "description"]}}
    knn = {"knn": {"field": "embedding", "query_vector": emb, "num_candidates": 50}}
    bm = (await es.search(index=ES_INDEX, body={"size": 20, "query": mm}))["hits"]["hits"]
    kn = (await es.search(index=ES_INDEX, body={"size": 20, "query": knn}))["hits"]["hits"]
    hyb = (await es.search(index=ES_INDEX, body={"size": 20, "query": {"bool": {"should": [
        {"multi_match": {**mm["multi_match"], "boost": 0.5}}, {"knn": {**knn["knn"], "boost": 4.0}}]}}}))["hits"]["hits"]
    rows = {}
    for h in bm + kn + hyb:
        rows[h["_source"]["id"]] = full_row(h)
    nb, nk = minmax(bm) if bm else {}, minmax(kn)
    fused = {i: 0.7 * nk.get(i, 0) + 0.3 * nb.get(i, 0) for i in set(nb) | set(nk)}
    fused_ids = sorted(fused, key=lambda i: -fused[i])[:20]
    res = {
        "bm25": [rows[h["_source"]["id"]] for h in bm[:5]],
        "knn": [rows[h["_source"]["id"]] for h in kn[:5]],
        "hybrid_current": [rows[h["_source"]["id"]] for h in hyb[:5]],
        "hybrid_current+rerank": rerank(q, [rows[h["_source"]["id"]] for h in hyb]),
        "knn+rerank": rerank(q, [rows[h["_source"]["id"]] for h in kn]),
        "norm_fused+rerank": rerank(q, [rows[i] for i in fused_ids]),
        "norm_fused": [rows[i] for i in fused_ids[:5]],
    }
    return res


async def retrieval2():
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    rows = []
    for qid, q, kind in all_queries():
        v = await variants2(q)
        pool = {}
        for lst in v.values():
            for p in lst:
                pool[str(p["id"])] = {**p, "description": p["description"][:240]}
        plist = list(pool.values())
        random.Random(qid).shuffle(plist)
        grades = await judge(llm, q, plist)
        rows.append({"id": qid, "kind": kind, "query": q,
                     "variants": {k: [str(p["id"]) for p in lst] for k, lst in v.items()},
                     "names": {str(p["id"]): p["name"] for p in plist}, "grades": grades})
        print("judged", qid, len(plist), flush=True)
        await asyncio.sleep(4)
    return rows


async def main():
    which = sys.argv[1]
    if which == "cache":
        res = await cache_tests()
    elif which == "retrieval2":
        res = await retrieval2()
    else:
        res = await retrieval_test()
    json.dump(res, open(f"{OUT}/{which}.json", "w"), indent=1)
    print("wrote", which)

asyncio.run(main())
