"""Does per-message preference extraction save a stated preference, and stay quiet on
ordinary shopping messages? Uses the real model and an in-memory SQLite database, so
it needs only GOOGLE_API_KEY (no stack). Run from backend/:
    python experiments/memory_per_message.py out.json
Each scenario replays an 8-message chat (4 customer messages, the preference among
neutral ones) and reports the final saved notes."""
import asyncio
import json
import sys
from contextlib import asynccontextmanager
from unittest import mock

sys.path.insert(0, ".")
sys.path.insert(0, "experiments")
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # noqa: E402

import conversations  # noqa: E402
from app.agent import _llm  # noqa: E402
from db import Base  # noqa: E402
from memory_scenarios import FILLER, SCENARIOS  # noqa: E402
from models_db import User  # noqa: E402


FAILED_CALLS = []


async def extract(uid, message):
    """One extraction; a call the model rejected (quota, 503) is retried, and counted
    as a failure if it never goes through, so it can't pass as 'nothing to save'."""
    for attempt in range(4):
        before = len(FAILED_CALLS)
        changed = await conversations.update_preferences_from_message(uid, message, _llm)
        if len(FAILED_CALLS) == before:
            return changed
        await asyncio.sleep(20 * (attempt + 1))
    return None


async def main(out_path):
    conversations.logger.exception = lambda *a, **k: FAILED_CALLS.append(a)
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    @asynccontextmanager
    async def session():
        async with factory() as s:
            yield s

    results = {"scenarios": [], "neutral_only": None}
    with mock.patch("conversations.get_session", session):
        for sc in SCENARIOS:
            async with factory() as s:
                user = User(email=f"{sc['id']}@t.dev", name="T")
                s.add(user)
                await s.commit()
                uid = user.id
            # 4 customer messages: three neutral ones from the filler list and the preference
            messages = [FILLER[0][0], FILLER[1][0], sc["says"], FILLER[2][0]]
            changed = []
            for m in messages:
                changed.append(await extract(uid, m))
                await asyncio.sleep(1)
            async with factory() as s:
                notes = await conversations.load_preferences(s, uid)
            kept = bool(notes) and any(k in notes.lower() for k in sc["note_kw"])
            results["scenarios"].append({"id": sc["id"], "changed_per_message": changed, "notes": notes, "kept": kept})
            print(sc["id"], "| kept" if kept else "| MISSING", "|", changed, "|", (notes or "")[:120], flush=True)

        # False positives: only neutral shopping messages, nothing should be saved
        async with factory() as s:
            user = User(email="neutral@t.dev", name="T")
            s.add(user)
            await s.commit()
            uid = user.id
        changed = []
        for q, _ in FILLER:
            changed.append(await extract(uid, q))
            await asyncio.sleep(1)
        async with factory() as s:
            notes = await conversations.load_preferences(s, uid)
        results["neutral_only"] = {"messages": len(FILLER), "saved_anything": any(c for c in changed if c), "notes": notes}
        print("neutral only:", len(FILLER), "messages, changed:", sum(changed), "| notes:", notes, flush=True)

    results["failed_calls_total"] = len(FAILED_CALLS)
    json.dump(results, open(out_path, "w"), indent=1)
    print("failed model calls (retried):", len(FAILED_CALLS))
    await engine.dispose()


asyncio.run(main(sys.argv[1]))
