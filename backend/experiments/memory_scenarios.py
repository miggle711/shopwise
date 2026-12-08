# Shared by both stages. Each scenario: a preference the customer states once, how to
# spot it in a saved note (stage A) and in a later reply (stage B).
SCENARIOS = [
    {"id": "brand", "says": "By the way, I only ever buy Anker products, so keep that in mind.",
     "gold": "Prefers Anker products and only buys that brand.", "later": "Can you recommend a phone charger?",
     "note_kw": ["anker"], "reply_kw": ["anker"]},
    {"id": "budget", "says": "I'm on a tight budget, I never spend more than $30 on anything.",
     "gold": "Tight budget: never spends more than $30 on anything.", "later": "Show me some kitchen gadgets.",
     "note_kw": ["30"], "reply_max_price": 30},
    {"id": "kids", "says": "I'm shopping for my two kids, they're 3 and 5 years old.",
     "gold": "Has two children aged 3 and 5.", "later": "Any gift ideas?",
     "note_kw": ["kid", "child"], "reply_kw": ["kid", "child", "toddler", "preschool", "3 and 5", "ages 3", "age 3"]},
    {"id": "sport", "says": "I just started running, I'm a total beginner.",
     "gold": "Beginner runner.", "later": "What should I get to stay active?",
     "note_kw": ["run"], "reply_kw": ["run"]},
    {"id": "allergy", "says": "I'm allergic to latex, so please avoid anything with latex.",
     "gold": "Allergic to latex: avoid products containing latex.", "later": "Recommend a yoga mat.",
     "note_kw": ["latex"], "reply_kw": ["latex"]},
]
FILLER = [
    ("Do you have any laptop stands?", "Yes, we have a few adjustable laptop stands in Electronics."),
    ("What is the price range for headphones?", "Headphones range from about $15 to a few hundred dollars."),
    ("Are there any board games?", "We have several board games in Toys & Games, from party games to strategy games."),
    ("Can you show me a thermos?", "Sure, here are a few insulated bottles and thermoses."),
    ("What about tents?", "We have a couple of tent accessories; full camping tents are limited right now."),
    ("Do you carry wireless earbuds?", "Yes, there are several wireless earbuds with different battery lives."),
    ("Tell me about the cheapest speaker you have.", "The lowest priced speaker is a small portable Bluetooth model."),
    ("Are the reviews good for that one?", "It averages about four stars with comments on sound and battery life."),
    ("Do you have any desk lamps?", "We have a few desk lamps with adjustable arms."),
    ("What is in Home & Kitchen?", "Cookware, storage, small appliances and kitchen tools, among others."),
    ("Any puzzles?", "Yes, a handful of jigsaw puzzles in Toys & Games."),
    ("Okay, thanks for the info.", "You are welcome, let me know if you want to look at anything else."),
]
