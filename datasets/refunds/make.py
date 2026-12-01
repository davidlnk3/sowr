"""Write a synthetic return-request dataset whose labels follow exactly from hidden facts.

Run from the repo root: python datasets/refunds/make.py
"""

import json
import random
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).parent
N_PER_LABEL = 5
N_VALIDATION_PER_LABEL = 1

ROOT = {
    "type": "choice",
    "instructions": (
        "Decide the outcome of this return request under the store's return policy. "
        "1) A request without a receipt or an order number is rejected. "
        "2) A defective item gets a full refund if it was bought at most 60 days before the message was sent; otherwise it is rejected. "
        "3) A final-sale item that is not defective is rejected. "
        "4) Any other item gets a full refund if it is unused and was bought at most 30 days before the message; "
        "store credit if it is used and was bought at most 30 days before, or unused and bought 31 to 45 days before; "
        "otherwise it is rejected."
    ),
    "criteria": {
        "Full refund": "The customer gets their money back",
        "Store credit": "The customer gets credit to spend in the store",
        "Reject": "The return is not accepted",
    },
}

PRODUCTS = ["wireless headphones", "blender", "winter jacket", "desk lamp", "coffee grinder", "running shoes",
            "backpack", "electric kettle", "phone case", "yoga mat", "bluetooth speaker", "hair dryer"]

CONDITION = {
    "unused": ["It's still sealed in the original box.", "I never opened it.",
               "I never used it, the tags are still on.", "It's untouched, I didn't even take it out of the packaging."],
    "used": ["I used it a few times but I just don't like it.", "We tried it for a weekend; it works fine but it's too big for us.",
             "I used it once and it's not really my style.", "It works, but after using it for a while it's not what I expected."],
    "defective": ["It stopped working properly after two uses.", "It arrived damaged.",
                  "It was faulty right out of the box.", "It fell apart after a week of normal use."],
}
FINAL_SALE = ["I got it from the clearance section, the tag said final sale.", "It was in the 'final sale, no returns' bin."]
NOT_FINAL_SALE = ["I paid full price for it.", "I got it 20% off during one of your promotions.", ""]
PROOF = ["My order number is #{n}.", "I still have the paper receipt.", "The order confirmation is in my email (order {n})."]
NO_PROOF = ["I paid cash and didn't keep the receipt.", "It was a gift, so I don't have a receipt or an order number.",
            "I don't have the receipt, but I still have the box and the manual."]
NOISE = ["I've been a customer for years.", "Your delivery was quick, at least.", "Please get back to me soon.",
         "I'd like my money back.", "I'd also be fine with store credit if that's easier.", ""]


def label(days, condition, final_sale, proof):
    if not proof:
        return "Reject"
    if condition == "defective":
        return "Full refund" if days <= 60 else "Reject"
    if final_sale:
        return "Reject"
    if condition == "unused" and days <= 30:
        return "Full refund"
    if (condition == "used" and days <= 30) or (condition == "unused" and days <= 45):
        return "Store credit"
    return "Reject"


def when(rng, sent, days):
    bought = sent - timedelta(days=days)
    if days % 7 == 0 and rng.random() < 0.4:
        return f"{days // 7} weeks ago"
    return rng.choice([f"on {bought:%B} {bought.day}", f"on {bought:%Y-%m-%d}", f"{days} days ago"])


def sample(rng):
    days = rng.choice([rng.randint(3, 30), rng.randint(31, 45), rng.randint(46, 60), rng.randint(61, 90), 30, 45, 60])
    condition = rng.choice(list(CONDITION))
    final_sale = rng.random() < 0.3
    proof = rng.random() < 0.8
    product = rng.choice(PRODUCTS)
    product = ("an " if product[0] in "aeiou" else "a ") + product
    sent = date(2026, 1, 1) + timedelta(days=rng.randint(0, 364))
    facts = [
        f"I bought {product} from you {when(rng, sent, days)}.",
        rng.choice(CONDITION[condition]),
        rng.choice(FINAL_SALE if final_sale else NOT_FINAL_SALE),
        rng.choice(PROOF if proof else NO_PROOF).format(n=rng.randint(10000, 99999)),
        rng.choice(NOISE),
    ]
    body = [facts[0]] + rng.sample(facts[1:], len(facts) - 1)
    message = f"Sent on {sent:%A, %B} {sent.day}, {sent.year}.\n\nHello, " + " ".join(s for s in body if s)
    return {"message": message}, label(days, condition, final_sale, proof)


def main():
    rng = random.Random(0)
    wanted = {lbl: N_PER_LABEL + N_VALIDATION_PER_LABEL for lbl in ROOT["criteria"]}
    by_label = {lbl: [] for lbl in wanted}
    while any(len(by_label[lbl]) < n for lbl, n in wanted.items()):
        state, lbl = sample(rng)
        if len(by_label[lbl]) < wanted[lbl]:
            by_label[lbl].append(state)
    validation = [(lbl, s) for lbl, states in by_label.items() for s in states[:N_VALIDATION_PER_LABEL]]
    items = [(lbl, s) for lbl, states in by_label.items() for s in states[N_VALIDATION_PER_LABEL:]]
    rng.shuffle(items)

    (HERE / "root.json").write_text(json.dumps(ROOT, indent=2) + "\n")
    for name, rows, prefix in (("items.jsonl", items, "i"), ("validation.jsonl", validation, "v")):
        lines = [json.dumps({"id": f"{prefix}{k}", "state": s, "label": lbl}) for k, (lbl, s) in enumerate(rows, 1)]
        (HERE / name).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
