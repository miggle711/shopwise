"""How does the real intent classifier route order and cart questions? Run inside the backend image, this dir mounted at /exp."""
import asyncio, json, sys
sys.path.insert(0, "/app")
from langchain_core.messages import AIMessage, HumanMessage
from app.graph import classify_intent

ORDERS = ["what are my orders?", "show me my order history", "I want to see what I ordered before", "where is my order?",
  "has my order shipped?", "can you check my past orders", "what did I buy last time", "list my previous purchases",
  "track my order", "order status", "did my order go through?", "how much did I pay for my last order",
  "what's the total of my last order", "I placed an order last week, can you look it up", "view my orders", "my orders",
  "show my purchase history", "when will my package arrive", "can I see my receipts", "what have I ordered from you"]
CART = ["what's in my cart?", "show my cart", "add the second one to my cart", "remove that from my cart",
  "change the quantity to 3", "how much is in my cart", "empty my cart", "view cart", "put it in my basket",
  "add 2 of those to the cart", "I want to check out", "can I see my shopping cart"]
PRODUCT = ["Show me waterproof jackets under $100", "gift for dad who loves grilling", "do you have Sony headphones",
  "compare laptops for college", "what's the cheapest tent", "recommend a speaker", "are there any yoga mats",
  "tell me about the Kindle"]
SMALL = ["hey, how are you?", "thanks, that's all", "good morning", "bye"]
HIST = [HumanMessage(content="show me waterproof jackets"), AIMessage(content="Here are three waterproof jackets: the Trailshield, the StormGuard and the RainPro.")]

PH = [HumanMessage(content="show me my orders"), AIMessage(content="response from graph - clarify node placeholder")]
GROUPS = [("orders", ORDERS, []), ("orders_after_product_chat", ORDERS, HIST), ("orders_after_a_placeholder_reply", ORDERS, PH),
          ("cart", CART, []), ("product (control)", PRODUCT, []), ("small talk (control)", SMALL, [])]

async def classify(text, hist):
    for attempt in range(3):
        r = await classify_intent({"input": text, "chat_history": hist})
        if not r.get("error"):
            return r["intent"], False
        await asyncio.sleep(30)
    return "clarify", True

async def main():
    out = []
    for name, items, hist in GROUPS:
        for text in items:
            runs = []
            for _ in range(2):
                intent, err = await classify(text, hist)
                runs.append({"intent": intent, "error": err})
                await asyncio.sleep(0.5)
            out.append({"group": name, "input": text, "runs": runs})
            print(name, "|", text, "|", [r["intent"] + ("!" if r["error"] else "") for r in runs], flush=True)
    json.dump(out, open("/exp/out/intent_routing.json", "w"), indent=1)

asyncio.run(main())
