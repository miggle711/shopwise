"""Stage A (runs in the backend container): does the real summariser save the preference?"""
import asyncio, json, sys, uuid
sys.path.insert(0, "/app"); sys.path.insert(0, "/exp")
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import settings
from conversations import load_preferences, maybe_summarise
from db import get_session, init_db
from models_db import User
from memory_scenarios import FILLER, SCENARIOS


def transcript(says, n_messages, at):
    """n_messages alternating human/ai messages, the preference stated in human message `at`."""
    msgs, i = [], 0
    while len(msgs) < n_messages:
        q, a = FILLER[i % len(FILLER)]
        i += 1
        msgs += [HumanMessage(content=q), AIMessage(content=a)]
    msgs = msgs[:n_messages]
    msgs[at] = HumanMessage(content=says)
    msgs[at + 1] = AIMessage(content="Noted, thanks for letting me know.")
    return msgs


async def main():
    await init_db()
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=settings.google_api_key)
    out = []
    for sc in SCENARIOS:
        for variant, n, at in (("long (24 messages)", 24, 4), ("short (8 messages)", 8, 2)):
            async with get_session() as s:
                u = User(email=f"mem-{sc['id']}-{variant[:3]}-{uuid.uuid4().hex[:6]}@t.dev", name="M", password_hash="x")
                s.add(u); await s.commit()
                msgs = transcript(sc["says"], n, at)
                try:
                    await maybe_summarise(f"memeval-{u.id}", msgs, llm, pg_session=s, user_id=u.id)
                    err = None
                except Exception as e:  # noqa: BLE001
                    err = str(e)[:200]
                note = await load_preferences(s, u.id)
            hit = bool(note) and any(k in note.lower() for k in sc["note_kw"])
            out.append({"scenario": sc["id"], "variant": variant, "saved": note is not None, "kept_the_fact": hit, "note": note, "error": err})
            print(sc["id"], variant, "saved" if note else "NOT saved", "| fact kept" if hit else "| fact missing", flush=True)
            await asyncio.sleep(2)
    json.dump(out, open("/exp/out/mem_a.json", "w"), indent=1)

asyncio.run(main())
