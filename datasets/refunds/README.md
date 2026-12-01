# refunds

A synthetic dataset of customer return requests. The root decision applies a stated return policy: Full refund, Store credit or Reject.

`make.py` samples hidden facts for each message: the purchase and message dates, the item's condition (unused, used or defective), whether it was final sale, and whether there is proof of purchase. It computes the label from those facts with the policy, so every label is exact. Each label has 5 items, plus one validation item. To answer correctly the Decider has to:

- work out the days between two dates, written as an ISO date, a month and day, or "N days/weeks ago"
- apply interacting rules with boundaries at 30, 45 and 60 days
- ignore distractors: "I have the box and the manual" is not proof of purchase, "20% off during a promotion" is not final sale, "works fine but too big" is used but not defective, and the customer's own request doesn't change the outcome

Regenerate with `python datasets/refunds/make.py` (seeded, so the output is always the same).
