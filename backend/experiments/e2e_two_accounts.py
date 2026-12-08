"""Black-box checks of auth, cart, orders and admin routes against the running backend
(http://localhost:8000). Reads JWT_SECRET_KEY from the environment only to forge test
tokens; it is never printed. Needs COMPOSE_DIR, OUT and ADMIN_API_KEY set."""
import base64, hashlib, hmac, json, os, subprocess, time, uuid
import urllib.request, urllib.error

BASE = "http://localhost:8000"
SECRET = os.environ["JWT_SECRET_KEY"]
RESULTS = []


def call(method, path, body=None, token=None, raw_auth=None):
    headers = {"content-type": "application/json"}
    if raw_auth is not None:
        headers["authorization"] = raw_auth
    elif token:
        headers["authorization"] = f"Bearer {token}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            txt = r.read().decode()
            return r.status, (json.loads(txt) if txt else None)
    except urllib.error.HTTPError as e:
        txt = e.read().decode()
        try:
            return e.code, json.loads(txt)
        except Exception:
            return e.code, txt


def b64(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def forge(sub, secret, alg="HS256", exp_delta=3600):
    header = b64(json.dumps({"alg": alg, "typ": "JWT"}).encode())
    payload = b64(json.dumps({"sub": str(sub), "exp": int(time.time()) + exp_delta}).encode())
    signing = f"{header}.{payload}".encode()
    sig = b"" if alg == "none" else hmac.new(secret.encode(), signing, hashlib.sha256).digest()
    return f"{header}.{payload}.{b64(sig)}"


def check(name, ok, detail=""):
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def finding(name, detail):
    RESULTS.append({"name": name, "ok": None, "detail": detail})
    print("INFO " + name + f"  [{detail}]", flush=True)


def sql(q):
    out = subprocess.run(["docker", "compose", "exec", "-T", "postgres", "psql", "-U", "postgres", "-d", "ecommerce", "-tA", "-c", q],
                         capture_output=True, text=True, cwd=os.environ["COMPOSE_DIR"])
    return out.stdout.strip()



ADMIN = os.environ["ADMIN_API_KEY"]
run = uuid.uuid4().hex[:8]
pw = "correct-horse-battery"
a = call("POST", "/auth/signup", {"email": f"a-{run}@test.dev", "password": pw, "name": "A"})[1]
b = call("POST", "/auth/signup", {"email": f"b-{run}@test.dev", "password": pw, "name": "B"})[1]
tokA, tokB, uidA, uidB = a["access_token"], b["access_token"], a["user_id"], b["user_id"]
check("health ok and two accounts created", call("GET", "/health")[0] == 200 and tokA and tokB)
prod = sql("select id from products order by id limit 1")
price = float(sql(f"select price from products where id='{prod}'"))
sidA, sidB = str(uuid.uuid4()), str(uuid.uuid4())

def cart(sid, **kw):
    s, r = call("GET", f"/cart/{sid}", **kw)
    return r

# --- #126 cart line ownership ---
call("POST", "/cart/add", {"session_id": sidA, "product_id": prod, "quantity": 2}, token=tokA)
line = cart(sidA, token=tokA)["items"][0]["id"]
s, _ = call("PATCH", f"/cart/item/{line}", {"session_id": sidB, "quantity": 9}, token=tokB)
q = cart(sidA, token=tokA)["items"][0]["quantity"]
check("#126 B cannot change A's cart line (404, quantity unchanged)", s == 404 and q == 2, f"status {s}, quantity {q}")
s, _ = call("DELETE", f"/cart/item/{line}?session_id=anon")
check("#126 an anonymous caller cannot delete A's line (404, line kept)", s == 404 and len(cart(sidA, token=tokA)["items"]) == 1, f"status {s}")
s, _ = call("DELETE", f"/cart/item/{line}?session_id={sidA}")
check("#126 a guest who is not the owner cannot delete it with the owner's session_id but no token", s == 404 and len(cart(sidA, token=tokA)["items"]) == 1, f"status {s}")
s, _ = call("PATCH", f"/cart/item/{line}", {"session_id": sidA, "quantity": 3}, token=tokA)
check("#126 A can change their own line", s == 200 and cart(sidA, token=tokA)["items"][0]["quantity"] == 3, f"status {s}")

# --- #127 product writes and /conversations ---
body = {"name": f"zz-test-{run}", "category": "Electronics", "price": 1.0}
for label, kw in (("no key", {}), ("wrong key", {"raw_auth": None})):
    pass
def prod_call(method, path, payload=None, key=None):
    headers = {"content-type": "application/json"}
    if key is not None:
        headers["x-admin-key"] = key
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode() if payload is not None else None, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        return e.code, None
s1, _ = prod_call("POST", "/products", body)
s2, _ = prod_call("POST", "/products", body, key="wrong")
check("#127 creating a product without the key or with a wrong key is 401", (s1, s2) == (401, 401), f"{s1}, {s2}")
s, p = prod_call("POST", "/products", body, key=ADMIN)
check("#127 creating a product with the admin key works", s == 201, str(s))
pid = p["id"]
s1, _ = prod_call("PATCH", f"/products/{pid}", {"price": 0.01})
s2, _ = prod_call("DELETE", f"/products/{pid}")
still = sql(f"select price from products where id='{pid}'")
check("#127 anonymous PATCH and DELETE are 401 and the product is untouched", (s1, s2) == (401, 401) and float(still) == 1.0, f"{s1}, {s2}, price {still}")
s1, _ = prod_call("PATCH", f"/products/{pid}", {"price": 2.0}, key=ADMIN)
s2, _ = prod_call("DELETE", f"/products/{pid}", key=ADMIN)
check("#127 PATCH and DELETE with the admin key work", (s1, s2) == (200, 200), f"{s1}, {s2}")
s, _ = call("GET", "/conversations")
check("#127 GET /conversations no longer exists", s in (404, 405), str(s))
sidV = str(uuid.uuid4())
call("POST", "/chat", {"session_id": sidV, "message": "hi, what categories do you have?"})
s, r = call("GET", "/conversations")
check("#127 after a guest chats, still nothing lists their session id", s in (404, 405) and sidV not in json.dumps(r), str(s))

# --- #128 checkout ---
addrA = int(sql(f"insert into addresses (user_id, street, city, state, zip_code, country) values ({uidA}, '1 St','Town','TS','00001','US') returning id").splitlines()[0])
s, r = call("POST", "/checkout", {"session_id": sidB, "address_id": addrA}, token=tokB)
check("#128 B cannot check out with A's address (400)", s == 400, f"{s}")
s, r = call("POST", "/checkout", {"session_id": sidA, "address_id": addrA}, token=tokA)
ok = s == 200 and r["order"]["items"][0]["quantity"] == 3
check("#128 A's checkout succeeds (200) with the right quantity", ok, f"{s} {str(r)[:110]}")
amount = sql("select amount from payments order by id desc limit 1")
check("#128 the payment equals quantity x price", abs(float(amount) - round(3 * price, 2)) < 0.01, f"payment {amount}, expected {round(3*price,2)}")
check("#128 A's cart is empty after checkout", cart(sidA, token=tokA)["items"] == [])
s, _ = call("POST", "/checkout", {"session_id": sidA, "address_id": addrA}, token=tokA)
check("#128 a second checkout with an empty cart is 400, not 500", s == 400, str(s))
s, o = call("GET", f"/orders/{sidA}", token=tokA)
check("#128 A sees their real order", s == 200 and len(o) == 1, f"{s} {len(o) if isinstance(o, list) else o}")
s, o = call("GET", f"/orders/{sidA}", token=tokB)
check("#128 B using A's session_id sees no orders", s == 200 and o == [], f"{s} {o}")
s, o = call("GET", f"/orders/{sidA}")
check("#128 an anonymous caller using A's session_id sees no orders", s == 200 and o == [], f"{s} {o}")

# --- #129 quantity limits ---
for qty in (-5, 0, 100, 10**9):
    s, _ = call("POST", "/cart/add", {"session_id": sidB, "product_id": prod, "quantity": qty}, token=tokB)
    check(f"#129 adding quantity {qty} is rejected (422)", s == 422, str(s))
check("#129 B's cart is still empty and the total is 0", cart(sidB, token=tokB)["items"] == [] and cart(sidB, token=tokB)["total"] == 0)
s, _ = call("POST", "/cart/add", {"session_id": sidB, "product_id": prod, "quantity": 99}, token=tokB)
check("#129 adding exactly 99 is accepted", s == 200, str(s))
s, _ = call("POST", "/cart/add", {"session_id": sidB, "product_id": prod, "quantity": 1}, token=tokB)
q = cart(sidB, token=tokB)["items"][0]["quantity"]
check("#129 adding 1 more to a line of 99 is a 400 and the line stays at 99", s == 400 and q == 99, f"{s}, quantity {q}")
lineB = cart(sidB, token=tokB)["items"][0]["id"]
s, _ = call("PATCH", f"/cart/item/{lineB}", {"session_id": sidB, "quantity": -1}, token=tokB)
check("#129 setting a negative quantity is rejected (422)", s == 422, str(s))
s, _ = call("PATCH", f"/cart/item/{lineB}", {"session_id": sidB, "quantity": 0}, token=tokB)
check("#129 setting the quantity to 0 removes the line", s == 200 and cart(sidB, token=tokB)["items"] == [], str(s))

# --- unchanged behaviour: token handling ---
call("POST", "/cart/add", {"session_id": sidB, "product_id": prod, "quantity": 1}, token=tokB)
for label, tok in {"wrong-secret": forge(uidB, "not-the-secret"), "alg=none": forge(uidB, "", alg="none"), "expired": forge(uidB, SECRET, exp_delta=-60)}.items():
    n = len(cart(sidB, token=tok)["items"])
    check(f"a {label} token does not authenticate as B", n == 0, f"items seen {n}")
check("(control) a correctly signed token for B does", len(cart(sidB, token=forge(uidB, SECRET))["items"]) == 1)

# --- the agent path ---
s, r = call("POST", "/chat", {"session_id": sidA, "message": "what are my orders?"}, token=tokA)
ra = str(r.get("response", r))[:300] if isinstance(r, dict) else str(r)
check("agent: A asking about orders sees the order", s == 200 and ("3" in ra or "order" in ra.lower()) and "don't have any" not in ra.lower(), ra[:160].replace("\n", " "))
s, r = call("POST", "/chat", {"session_id": sidA, "message": "what are my orders?"}, token=tokB)
rb = str(r.get("response", r))[:300] if isinstance(r, dict) else str(r)
check("agent: B asking with A's session_id sees no orders", s == 200 and ("don't have" in rb.lower() or "no " in rb.lower() or "haven't" in rb.lower()), rb[:160].replace("\n", " "))

json.dump(RESULTS, open(os.environ["OUT"], "w"), indent=1)
print("done", sum(r["ok"] is True for r in RESULTS), "pass,", sum(r["ok"] is False for r in RESULTS), "fail")
