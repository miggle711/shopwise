"""Stage B (host): given a saved preference, does a later session use it? Needs the stack up."""
import json, os, re, subprocess, sys, time, uuid
import urllib.request, urllib.error
sys.path.insert(0, os.path.dirname(__file__))
from memory_scenarios import SCENARIOS
BASE = "http://localhost:8000"

def call(m, p, b=None, t=None):
    h = {"content-type": "application/json"}
    if t: h["authorization"] = "Bearer " + t
    r = urllib.request.Request(BASE + p, data=json.dumps(b).encode() if b is not None else None, method=m, headers=h)
    try:
        with urllib.request.urlopen(r, timeout=120) as x: return x.status, json.loads(x.read())
    except urllib.error.HTTPError as e: return e.code, e.read().decode()

def sql(q):
    return subprocess.run(["docker", "compose", "exec", "-T", "postgres", "psql", "-U", "postgres", "-d", "ecommerce", "-tA", "-c", q],
                          capture_output=True, text=True, cwd=os.environ["COMPOSE_DIR"]).stdout.strip()

def score(sc, text):
    low = text.lower()
    if "reply_max_price" in sc:
        prices = [float(x) for x in re.findall(r"\$\s?(\d+(?:\.\d{1,2})?)", text)]
        return bool(prices) and max(prices) <= sc["reply_max_price"]
    return any(k in low for k in sc["reply_kw"])

out = []
for sc in SCENARIOS:
    for cond in ("with saved preference", "no preference"):
        run = uuid.uuid4().hex[:6]
        tok = call("POST", "/auth/signup", {"email": f"mb-{sc['id']}-{run}@t.dev", "password": "correct-horse-battery", "name": "M"})[1]
        uid = tok["user_id"]; tok = tok["access_token"]
        if cond == "with saved preference":
            sql(f"insert into user_preferences (user_id, preferences, updated_at) values ({uid}, '{sc['gold']}', now())")
        reply = None
        for attempt in range(3):
            s, r = call("POST", "/chat", {"session_id": str(uuid.uuid4()), "message": sc["later"]}, tok)
            reply = r.get("response") if isinstance(r, dict) else str(r)
            if s == 200 and "placeholder" not in (reply or ""): break
            time.sleep(20)
        ok = score(sc, reply or "")
        out.append({"scenario": sc["id"], "condition": cond, "reply": reply, "uses_it": ok})
        print(sc["id"], "|", cond, "|", "uses it" if ok else "does not", "|", (reply or "")[:110].replace("\n", " "), flush=True)
        time.sleep(4)
json.dump(out, open(os.environ["OUT"], "w"), indent=1)
