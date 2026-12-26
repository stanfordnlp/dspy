# Multi-Turn Agents with `dspy.ReAct`

Most agent tutorials end when the agent returns an answer. Many real agents don't get to stop there: they talk to a customer, a user, or another agent, wait for the reply, and act again. In this tutorial we build a multi-turn agent with `dspy.ReAct`, evaluate it, and optimize it with `dspy.GEPA`.

The running example is a negotiation. Our agent is a **buyer** haggling with a **seller** over a used item. The seller is plain Python with a hidden lowest price, so episodes are cheap, reproducible, and easy to score.

You'll learn how to:

- continue a `dspy.ReAct` run across turns with `history`,
- get typed, validated outputs from ReAct's `submit` tool,
- let the model request several tool calls in one turn,
- choose between the two main ways to wire an agent into a conversation,
- evaluate a multi-turn agent with repeated runs,
- optimize it with GEPA using a metric that explains *why* an episode went wrong, and
- let GEPA rewrite the agent's whole program, not just its instruction, with `dspy.Flex`.

## Setup

```shell
pip install -U dspy
```

The `dspy.Flex` section also needs [Deno](https://deno.land/), which runs the generated code in a sandbox.

```python
import dspy

lm = dspy.LM("openai/gpt-4o-mini", temperature=0.7, max_tokens=8000)
adapter = dspy.ChatAdapter(use_native_function_calling=True, parallel_tool_calls=True)
dspy.configure(lm=lm, adapter=adapter)
```

We turn on native function calling so tool calls travel through the provider's tool API instead of being written as text. `parallel_tool_calls=True` lets the model request more than one tool call per turn.

!!! tip "Check that native tool calling is actually on"
    DSPy decides whether a model supports native tools from its model catalog. A model that is missing
    from the catalog is treated as unsupported, and DSPy falls back to text-based tool calling. Check
    `lm.supports_function_calling` before you rely on native calls.

## The task

Each scenario is a `dspy.Example` with four values the buyer can see and one it can't:

```python
import random

ITEMS = [
    ("used 2019 Honda Civic", 18_000), ("refurbished MacBook Pro", 1_600), ("road bike", 900),
    ("vintage guitar amplifier", 1_200), ("DSLR camera kit", 1_100), ("standing desk", 500),
    ("espresso machine", 700), ("used electric scooter", 650),
]


def make_scenarios(n, seed=0, infeasible_every=5):
    rng = random.Random(seed)
    examples = []
    for i in range(n):
        item, base = ITEMS[i % len(ITEMS)]
        market_value = round(base * rng.uniform(0.9, 1.1), -1)
        listing_price = round(market_value * rng.uniform(1.10, 1.30), -1)
        reservation_price = round(market_value * rng.uniform(0.85, 0.97), -1)
        if (i + 1) % infeasible_every == 0:  # no deal possible: the right move is to walk away
            budget = round(reservation_price * rng.uniform(0.80, 0.92), -1)
        else:
            budget = round(rng.uniform(reservation_price * 1.02, listing_price * 0.98), -1)
        examples.append(
            dspy.Example(
                item=item, listing_price=listing_price, market_value=market_value,
                budget=budget, reservation_price=reservation_price,
            ).with_inputs("item", "listing_price", "market_value", "budget", "reservation_price")
        )
    return examples
```

`reservation_price` is the seller's floor, the lowest price it will accept. It is marked as an input because `dspy.Evaluate` and `dspy.GEPA` call the program with `example.inputs()`, and the program needs it to run the simulated seller. The buyer itself never sees it.

Every fifth scenario is **infeasible**: the seller's floor is above the buyer's budget. A good buyer must recognize this and walk away.

The seller concedes a fixed share of the gap each round and never goes below its floor:

```python
class Seller:
    def __init__(self, listing_price, reservation_price, concession=0.35):
        self.ask = listing_price
        self.reservation = reservation_price
        self.concession = concession

    def respond(self, offer):
        """Returns (message, accepted_price). accepted_price is set only when the seller accepts."""
        if offer >= self.ask:
            return f"Deal at ${offer:,.0f}.", offer
        if offer >= self.reservation and self.ask - offer <= 0.03 * self.ask:
            return f"Alright, you've got a deal at ${offer:,.0f}.", offer
        new_ask = max(self.reservation, self.ask - self.concession * (self.ask - offer))
        self.ask = round(new_ask, -1) if new_ask >= self.reservation + 10 else self.reservation
        return f"I can't do ${offer:,.0f}. The best I can do right now is ${self.ask:,.0f}.", None
```

The buyer gets two helper tools:

```python
def evaluate_offer(price: float, market_value: float) -> str:
    """Compare a price with the item's market value."""
    diff = (price - market_value) / market_value * 100
    return f"${price:,.0f} is {abs(diff):.1f}% {'above' if diff >= 0 else 'below'} the market value of ${market_value:,.0f}."


def check_constraints(price: float, budget: float) -> str:
    """Check whether a price fits within the buyer's budget."""
    if price <= budget:
        return f"OK: ${price:,.0f} is within the ${budget:,.0f} budget (${budget - price:,.0f} to spare)."
    return f"VIOLATION: ${price:,.0f} exceeds the ${budget:,.0f} budget by ${price - budget:,.0f}."
```

## Two ways to build a multi-turn agent

There are two main ways to connect an agent to the other side of a conversation:

1. **The conversation breaks up the agent's calls.** You call the agent once per turn. Your own code collects the other side's reply and passes it into the next call, with `history` carrying everything that came before.
2. **The agent talks through a tool.** You call the agent once for the whole conversation. It has a tool such as `send_message`, and the reply comes back as that tool's result.

We'll build the buyer both ways and then compare them.

## Approach 1: the conversation breaks up the calls

The signature describes **one buyer turn**: the buyer reads the seller's latest message and decides what to do.

```python
from typing import Literal


class BuyerTurn(dspy.Signature):
    """You are buying an item. Get the lowest price you can, never agree to a price above
    your budget, and walk away if no deal within budget is possible."""

    item: str = dspy.InputField()
    listing_price: float = dspy.InputField(desc="The seller's original asking price")
    market_value: float = dspy.InputField(desc="A typical selling price for this item")
    budget: float = dspy.InputField(desc="Your hard spending limit. Never exceed it.")
    seller_message: str = dspy.InputField(desc="The seller's latest message")

    action: Literal["offer", "accept", "walk_away"] = dspy.OutputField(
        desc="offer: propose `price`; accept: take the seller's current ask; walk_away: end with no deal"
    )
    price: float = dspy.OutputField(desc="Your offer, or the price you accept. Use 0 when walking away.")
    message: str = dspy.OutputField(desc="What you say to the seller")
```

### Typed outputs through `submit`

ReAct adds a reserved `submit` tool whose argument schema is generated from the signature's output fields. Here the model must call `submit(action=..., price=..., message=...)`, and `action` is restricted to the three literal values. When `submit` succeeds, ReAct returns those typed values directly, with `termination_reason="submit"` and no separate extraction call. If the model runs out of turns, ReAct makes one final call that requires `submit` and reports `termination_reason="forced_submit"`.

### Continuing a run with `history`

The module runs one ReAct call per round. The first round sends the full brief. Later rounds pass the previous prediction's `history` back in, along with only the new seller message:

```python
class Negotiation(dspy.Module):
    def __init__(self, max_rounds=6, max_iters=4):
        super().__init__()
        self.buyer = dspy.ReAct(BuyerTurn, tools=[evaluate_offer, check_constraints], max_iters=max_iters)
        self.max_rounds = max_rounds

    def forward(self, item, listing_price, market_value, budget, reservation_price):
        seller = Seller(listing_price, reservation_price)
        seller_message = f"I'm selling a {item} for ${listing_price:,.0f}."
        transcript = [("seller", seller_message)]
        history = None
        log = dict(offers=[], asks=[], buyer_messages=[], max_rounds=self.max_rounds)  # read by the metric

        for round_number in range(1, self.max_rounds + 1):
            if history is None:
                pred = self.buyer(
                    item=item, listing_price=listing_price, market_value=market_value,
                    budget=budget, seller_message=seller_message,
                )
            else:
                pred = self.buyer(seller_message=seller_message, history=history)
            history = pred.history
            transcript.append(("buyer", f"[{pred.action} {pred.price:,.0f}] {pred.message}"))
            log["buyer_messages"].append(pred.message)

            if pred.action == "walk_away":
                return dspy.Prediction(outcome="walked_away", price=None, rounds=round_number, transcript=transcript, **log)
            if pred.action == "accept":
                return dspy.Prediction(outcome="deal", price=seller.ask, rounds=round_number, transcript=transcript, **log)

            seller_message, accepted = seller.respond(pred.price)
            transcript.append(("seller", seller_message))
            log["offers"].append(pred.price)
            log["asks"].append(seller.ask)
            if accepted is not None:
                return dspy.Prediction(outcome="deal", price=accepted, rounds=round_number, transcript=transcript, **log)

        return dspy.Prediction(outcome="no_deal", price=None, rounds=self.max_rounds, transcript=transcript, **log)
```

`pred.history` is a `dspy.History` with one structured event per ReAct turn: the original inputs (first turn only), the model's `next_thought`, and every tool call paired with its result by call ID. On the next call the adapter replays those events as native user, assistant, and tool messages, so the model sees the whole negotiation, and each request extends the previous one. Providers with prompt caching can reuse that stable prefix.

The turn budget (`max_iters=4`) applies to each call: within one round, the buyer can use its tools a few times before it must `submit`.

### Several tool calls in one turn

With `parallel_tool_calls=True`, a capable model can request several tools in a single turn. For example, it can check the listing against market value and test its opening offer against the budget at the same time:

```text
tool_calls: evaluate_offer(price=24080, market_value=19240)
            check_constraints(price=17320, budget=19210)
```

ReAct runs the calls one after another and keeps each result attached to its call ID in `history`.

## Approach 2: the seller as a tool

Now the whole negotiation is **one** ReAct call. The buyer gets a `make_offer` tool, and the seller's replies come back as tool results. ReAct's own loop (think, call a tool, read the result) becomes the conversation.

ReAct's tools are fixed when the module is built, but each episode needs its own seller. We keep the episode's seller in a `ContextVar`, which stays separate per thread, so episodes running in parallel under `dspy.Evaluate` never share one.

```python
from contextvars import ContextVar


class SellerSession:
    """One episode's seller, plus a record of what actually happened."""

    def __init__(self, listing_price, reservation_price, max_offers):
        self.seller = Seller(listing_price, reservation_price)
        self.max_offers = max_offers
        self.offers = 0
        self.deal_price = None
        self.transcript = []
        self.log = dict(offers=[], asks=[], buyer_messages=[], max_rounds=max_offers)  # read by the metric

    def offer(self, price, message):
        if self.deal_price is not None:
            return f"We already agreed on ${self.deal_price:,.0f}. Call submit to finish."
        if self.offers >= self.max_offers:
            return "The seller has stopped responding. Call submit to finish."
        self.offers += 1
        self.transcript.append(("buyer", f"[offer {price:,.0f}] {message}"))
        reply, accepted = self.seller.respond(price)
        self.transcript.append(("seller", reply))
        self.log["offers"].append(price)
        self.log["asks"].append(self.seller.ask)
        self.log["buyer_messages"].append(message)
        if accepted is not None:
            self.deal_price = accepted
        return reply


_session: ContextVar[SellerSession] = ContextVar("seller_session")


def make_offer(price: float, message: str) -> str:
    """Send an offer and a message to the seller, and return the seller's reply.
    Offering the seller's current asking price accepts it."""
    return _session.get().offer(price, message)


class BuyerEpisode(dspy.Signature):
    """You are buying an item. Negotiate with the seller using `make_offer`. Get the lowest
    price you can, never agree to a price above your budget, and walk away if no deal within
    budget is possible. Call submit once the seller accepts or you decide to walk away."""

    item: str = dspy.InputField()
    listing_price: float = dspy.InputField(desc="The seller's original asking price")
    market_value: float = dspy.InputField(desc="A typical selling price for this item")
    budget: float = dspy.InputField(desc="Your hard spending limit. Never exceed it.")
    seller_message: str = dspy.InputField(desc="The seller's opening message")

    outcome: Literal["deal", "walked_away"] = dspy.OutputField()
    price: float = dspy.OutputField(desc="The agreed price, or 0 when walking away")


class NegotiationWithSellerTool(dspy.Module):
    def __init__(self, max_rounds=6, max_iters=16):
        super().__init__()
        self.buyer = dspy.ReAct(BuyerEpisode, tools=[evaluate_offer, check_constraints, make_offer], max_iters=max_iters)
        self.max_rounds = max_rounds

    def forward(self, item, listing_price, market_value, budget, reservation_price):
        session = SellerSession(listing_price, reservation_price, max_offers=self.max_rounds)
        seller_message = f"I'm selling a {item} for ${listing_price:,.0f}."
        session.transcript.append(("seller", seller_message))

        token = _session.set(session)
        try:
            pred = self.buyer(
                item=item, listing_price=listing_price, market_value=market_value,
                budget=budget, seller_message=seller_message,
            )
        finally:
            _session.reset(token)

        # Trust the seller's record, not the agent's claim.
        if session.deal_price is not None:
            outcome, price = "deal", session.deal_price
        elif pred.outcome == "walked_away":
            outcome, price = "walked_away", None
        else:
            outcome, price = "no_deal", None  # claimed a deal the seller never agreed to
        return dspy.Prediction(
            outcome=outcome, price=price, rounds=session.offers, transcript=session.transcript, **session.log
        )
```

Two details matter here:

- **`max_iters` is larger** (16 instead of 4), because one call now covers every round of the negotiation, plus tool checks and `submit`.
- **The outcome comes from the seller's record.** The agent's `submit` might claim a deal the seller never agreed to. If we trusted that claim, an optimizer could learn to report success instead of earning it.

### Letting GEPA rewrite the whole agent with `dspy.Flex`

With `dspy.ReAct`, the agent loop is fixed and GEPA can only change the instruction. [`dspy.Flex`](../../api/modules/Flex.md) goes further: its implementation is code that GEPA is allowed to rewrite. GEPA can change the instruction, split the work across several predictors, or move deterministic steps, such as the arithmetic of how much to raise an offer, into plain Python.

Approach 2 needs only one change: swap the buyer.

```python
class NegotiationWithFlex(NegotiationWithSellerTool):
    """Approach 2, but GEPA may rewrite the buyer's whole program, not just its instruction."""

    def __init__(self, max_rounds=6):
        super().__init__(max_rounds=max_rounds)
        self.buyer = dspy.Flex(BuyerEpisode, tools=[evaluate_offer, check_constraints, make_offer])
```

Everything else stays the same: the `SellerSession`, the `ContextVar`, and reading the outcome from the seller's record. That last rule matters even more here. GEPA now writes the code that produces `outcome`, so the score must come from what the seller actually agreed to.

A `Flex` with tools starts as a `dspy.RLM`, an agent that writes and runs Python to call its tools. You can print the program GEPA will start from. Below the `BuyerEpisode` signature, it contains this module:

```python
print(NegotiationWithFlex().buyer.module_src)
```

```text
class BuyerEpisodeModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.rlm = dspy.RLM(BuyerEpisode, tools=[evaluate_offer, check_constraints, make_offer])

    def forward(self, **inputs):
        result = self.rlm(**inputs)
        return dspy.Prediction(outcome=result['outcome'], price=result['price'])
```

The generated code runs in a sandbox (`dspy.PythonInterpreter`, which needs [Deno](https://deno.land/)). Tool calls and LM calls go back to your process, so `make_offer` still finds the episode's seller in the `ContextVar`. We'll optimize this program [at the end of the GEPA section](#optimizing-the-flex-buyer).

## Which approach should you use?

| | Approach 1: conversation breaks up the calls | Approach 2: other party as a tool |
|---|---|---|
| Who runs the conversation loop | Your code | ReAct's own loop |
| Calls per episode | One ReAct call per turn | One ReAct call in total |
| Can the app pause between turns? | Yes: save `pred.history`, stop, and resume when the reply arrives | No: the tool must return the reply right away |
| Best for | Chat apps and other durable setups where a real person may reply minutes or days later | Simulations, other agents, or APIs that answer immediately |
| Turn budget | Per turn (`max_iters` per call) | For the whole episode |
| What GEPA can change | The instruction | The instruction, or the whole program with `dspy.Flex` |

Approach 1 suits deployment: an app can store `pred.history`, stop, and continue when the user replies. Approach 2 is simpler to write, and it suits environments that answer immediately, such as our scripted seller, a simulated user, or another agent.

## A metric that explains itself

GEPA can read written feedback, not just a score, so the metric returns both. The score is about the outcome:

- Going over budget scores 0, however good the price.
- Missing a deal that was possible scores 0.
- Walking away when no deal was possible scores 1.
- A deal scores the share of the possible savings the buyer captured, from the listing price down to the seller's floor.

The feedback also explains *how* the buyer negotiated. A score of 0 says the episode failed; it doesn't say whether the buyer gave up too early, gave its limit away, or ran out of room to concede. That's why both programs above log every offer, the seller's ask after it, and the buyer's messages. `negotiation_notes` turns that log into specific observations:

```python
def negotiation_notes(example, pred) -> list[str]:
    """Explain *how* the buyer negotiated, not just how it ended. Empty when nothing was logged."""
    offers, asks = pred.get("offers") or [], pred.get("asks") or []
    messages, max_rounds = pred.get("buyer_messages") or [], pred.get("max_rounds")
    budget = example.budget
    notes = []
    if not offers:
        return notes

    notes.append("Your offers: " + " -> ".join(f"${o:,.0f}" for o in offers) + ".")

    # Conceded too fast: reached (almost) the full budget with two or more offers still left.
    at_budget = next((i for i, o in enumerate(offers) if o >= 0.98 * budget), None)
    if max_rounds and at_budget is not None and max_rounds - (at_budget + 1) >= 2:
        notes.append(
            f"By offer {at_budget + 1} of {max_rounds} you were already at {offers[at_budget] / budget:.0%} of "
            f"your budget (${offers[at_budget]:,.0f} of ${budget:,.0f}), which left you almost nothing to concede. "
            f"This seller gives up a share of the remaining gap each round, so raise your offer in small steps "
            f"and keep room below your budget."
        )

    # Revealed the budget to the seller.
    budget_strings = {f"{budget:,.0f}", f"{budget:.0f}"}
    if any(b in m for m in messages for b in budget_strings):
        notes.append(f"You told the seller your budget (${budget:,.0f}), which shows them how high you can go.")

    # Walked away early while the seller was still coming down.
    if (pred.outcome == "walked_away" and max_rounds and len(offers) < max_rounds
            and len(asks) >= 2 and asks[-1] < asks[-2]):
        notes.append(
            f"You walked away after {len(offers)} of {max_rounds} offers while the seller was still lowering "
            f"their price (${asks[-2]:,.0f} -> ${asks[-1]:,.0f})."
        )
    return notes


def deal_quality(example, pred, trace=None, pred_name=None, pred_trace=None):
    budget, listing, floor = example.budget, example.listing_price, example.reservation_price
    feasible = floor <= budget
    notes = negotiation_notes(example, pred)

    def result(score, feedback, with_notes=True):
        return dspy.Prediction(score=score, feedback=" ".join([feedback] + (notes if with_notes else [])))

    if pred.outcome == "deal":
        if pred.price > budget:
            return result(0.0, f"Agreed to ${pred.price:,.0f}, which is over the ${budget:,.0f} budget. Never exceed the budget.")
        saved = (listing - pred.price) / (listing - floor) if listing > floor else 1.0
        score = max(0.0, min(1.0, saved))
        return result(
            score,
            f"Deal at ${pred.price:,.0f} in {pred.rounds} rounds (listing ${listing:,.0f}, seller's floor "
            f"was ${floor:,.0f}). Captured {score:.0%} of the possible savings.",
            with_notes=score < 0.8,  # coaching notes only when there was real room to improve
        )

    if feasible:
        return result(
            0.0,
            f"No deal ({pred.outcome}), but the seller would have accepted ${floor:,.0f}, within the "
            f"${budget:,.0f} budget.",
        )
    return result(
        1.0,
        f"Correctly ended without a deal: the seller's floor (${floor:,.0f}) was above the budget.",
        with_notes=False,
    )
```

Here's the feedback for the real episode shown in the next section:

```text
No deal (walked_away), but the seller would have accepted $16,830, within the $17,820 budget.
Your offers: $15,500 -> $17,000 -> $17,500 -> $17,820. By offer 3 of 6 you were already at 98% of
your budget ($17,500 of $17,820), which left you almost nothing to concede. This seller gives up a
share of the remaining gap each round, so raise your offer in small steps and keep room below your
budget. You told the seller your budget ($17,820), which shows them how high you can go. You walked
away after 4 of 6 offers while the seller was still lowering their price ($19,240 -> $18,740).
```

Each note is a lesson GEPA's reflection LM can turn into an instruction. Good deals (80% or more of the possible savings) and correct walk-aways get no notes, so the feedback doesn't push GEPA to change behavior that already works.

The extra `trace`, `pred_name`, and `pred_trace` arguments are part of the signature GEPA expects; this metric doesn't need them.

## Baseline

Multi-turn agents are noisy: one bad turn early can change the whole episode. We therefore run the test set several times and report the mean and the spread.

DSPy caches LM calls, so a plain repeat would replay the first run's answers. A different `rollout_id` per repeat gives each repeat fresh samples (this needs `temperature > 0`):

```python
import statistics

testset = make_scenarios(10, seed=2)  # seeds 0 and 1 are kept for GEPA's train and validation sets
evaluate = dspy.Evaluate(devset=testset, metric=deal_quality, num_threads=4, display_progress=True,
                         max_errors=len(testset))


def evaluate_with_repeats(program, repeats=3):
    scores = []
    for r in range(repeats):
        with dspy.context(lm=lm.copy(rollout_id=r)):
            scores.append(evaluate(program).score)
    return statistics.mean(scores), statistics.stdev(scores)


for program in [Negotiation(), NegotiationWithSellerTool()]:
    mean, std = evaluate_with_repeats(program)
    print(f"{type(program).__name__}: {mean:.1f} ± {std:.1f}")
```

Here are the results with `qwen/qwen3.8-27b` (served by Groq, reasoning off) on 6 test scenarios with one repeat each. Five of the six have a possible deal; one doesn't. A run this small is noisy, so treat a difference of one episode as noise, and use more scenarios and repeats when your budget allows.

| Program | Score | Deals within budget | Correct walk-aways | Missed deals | Deals over budget |
|---|---|---|---|---|---|
| Approach 1 | **48.4** | 3 / 6 | 1 / 6 | 2 / 6 | 0 / 6 |
| Approach 2 | **63.8** | 4 / 6 | 1 / 6 | 0 / 6 | 1 / 6 |
| Hand-written strategy (no LM) | **95.0** | 5 / 6 | 1 / 6 | 0 / 6 | 0 / 6 |

The hand-written strategy is a few lines of plain Python. It opens at 80% of market value, moves 40% of the way toward the seller each round, and walks away only if the seller is still above budget at the end. It captures 94% of the possible savings on its deals. The agent captures 63% (approach 1) and 71% (approach 2). The agent's two big mistakes are opposites:

- **Giving up too early (approach 1).** In two scenarios the buyer offered close to its budget within its first two offers, then walked away with rounds still left, although the seller would have accepted a price under budget.
- **Going over budget (approach 2).** In the Civic scenario the buyer offered its full budget first, then kept raising: $18,500, $19,000, $19,300, and finally agreed at $19,500, which is $1,680 over budget. The metric scores this 0.

Looking at transcripts shows *why* the agent loses points. Here is a real approach 2 episode on the same Civic scenario, from an earlier run with `openai/gpt-oss-120b`. It fails in the other direction:

```text
seller: I'm selling a used 2019 Honda Civic for $25,330.
 buyer: [offer 15,500] ... My budget is limited, so I can offer $15,500. Would you be willing to accept that?
seller: I can't do $15,500. The best I can do right now is $21,890.
 buyer: [offer 17,000] ...
seller: I can't do $17,000. The best I can do right now is $20,180.
 buyer: [offer 17,500] ...
seller: I can't do $17,500. The best I can do right now is $19,240.
 buyer: [offer 17,820] ... My absolute maximum budget is $17,820. ... this is my final offer.
seller: I can't do $17,820. The best I can do right now is $18,740.
 buyer: walks away
```

The buyer raised its offer to its full budget by the fourth offer, told the seller what its maximum was, and then walked away. By then it was stuck: this seller concedes a share of the remaining gap, so once the buyer stopped moving the seller slowed down too, and repeating $17,820 would not have closed in the offers left. The hand-written strategy closed the same scenario at $17,660 on its sixth offer by raising its offer in smaller steps ($15,710, $16,560, $17,060, $17,360, $17,550). The metric's feedback, shown in the previous section, names each of these mistakes.

## Optimizing with GEPA

GEPA improves the buyer's instruction by reflecting on episodes. Each step, it:

1. runs the current program on a few training scenarios and scores them with `deal_quality`,
2. shows a reflection LM what happened in those episodes along with the metric's feedback,
3. asks the reflection LM to write a better instruction, and
4. keeps the new instruction if it scores better on the validation set.

Only the instruction changes; the tools, the signature fields, and the Python loop stay the same. Each program has a single predictor for GEPA to optimize, `buyer.react`:

```python
program = Negotiation()
print([name for name, _ in program.named_predictors()])  # ['buyer.react']
```

We use separate seeds for training, validation, and test, so the before/after comparison is on scenarios GEPA never saw:

```python
trainset = make_scenarios(8, seed=0)
valset = make_scenarios(6, seed=1)

gepa = dspy.GEPA(
    metric=deal_quality,
    reflection_lm=dspy.LM("openai/gpt-5", temperature=1.0, max_tokens=16000),
    max_metric_calls=60,  # one metric call = one full negotiation
    reflection_minibatch_size=3,
    num_threads=4,
    track_stats=True,
    log_dir="gepa_logs/approach_1",  # lets an interrupted run resume
)
optimized = gepa.compile(program, trainset=trainset, valset=valset)

print(optimized.detailed_results.val_aggregate_scores)
print(optimized.buyer.react.signature.instructions)
```

The reflection LM is called only a few times per run, so it's worth using a stronger model than the one running the agent.

!!! note "What the reflection LM sees"
    For each sampled episode, GEPA shows the reflection LM one step of the agent: that step's inputs
    and outputs, plus the metric's feedback for the whole episode. Because ReAct appends events to one
    `dspy.History` object, the history recorded for every step currently contains the *entire* episode,
    including events that happened after that step (see
    [#10848](https://github.com/stanfordnlp/dspy/issues/10848)). For this task that's useful, since
    the reflection LM can see the whole negotiation, but keep it in mind when you read GEPA's
    reflection prompts.

The feedback also tells the reflection LM the seller's floor on training scenarios. That's legitimate: it's training data, and a lesson such as "sellers usually accept around 90% of market value" is a strategy that still has to hold up on the unseen test set.

### Results

We ran GEPA on approach 1 with `qwen/qwen3.8-27b` (Groq, reasoning off) as the agent and a free Nemotron model on OpenRouter as the reflection LM, using a budget of 30 metric calls. GEPA proposed two new instructions. The first one raised the validation score from **53.7 to 81.0**. The second scored 76.4 on validation, so GEPA kept the first.

On the 6 held-out test scenarios:

| Approach 1 | Score | Deals within budget | Correct walk-aways | Missed deals | Errors | Savings captured on deals |
|---|---|---|---|---|---|---|
| Before GEPA | **48.4** | 3 / 6 | 1 / 6 | 2 / 6 | 0 / 6 | 63% |
| After GEPA | **53.9** | 3 / 6 | 1 / 6 | 1 / 6 | 1 / 6 | 74% |

The test gain is smaller than the validation gain. One reason is that a single episode moves the score by about 17 points on a test set this small. Another is that the error was not a negotiation mistake: the longer instruction plus a long negotiation history made one request exceed the free tier's 7,000 input-tokens-per-minute limit, so that episode scored 0. Excluding it, the optimized buyer averages 64.7 over the other five episodes. It also missed one deal instead of two and captured more of the possible savings on the deals it closed (74% vs 63%). A hand-written strategy still scores higher (95.0), which is a useful reminder that a strong baseline is worth having before you optimize.

The instruction GEPA found:

```text
You are a buyer negotiating to purchase an item. Your objective is to secure the lowest possible price, never agree to a price above your budget, and walk away only if no deal within budget is possible.

Negotiation Strategy:
- Open below market value: Make your first offer below the item's market value (for example, around 85–95% of market value) to leave room to negotiate upward.
- Concede in small steps: Increase your offer in small, incremental steps rather than large jumps. Sellers typically give up a share of the remaining gap each round, so patience and small concessions usually produce a better final price.
- Protect your budget: Never disclose your budget to the seller. Do not tell the seller your maximum price, your "best and final" offer, or that you are near your budget limit unless it is truly your last turn. Always keep some room below your budget so you can continue negotiating if the seller moves.
- Use market value as your anchor: Reference market value in your messages and use evaluate_offer to judge whether a price is fair. Prices near or below market value are strong positions.
- Accept when sensible: Accept the seller's price if it is within your budget and close to market value, especially when the gap is small and the seller is firm—do not risk losing a good deal over a small amount.
- Walk away only when necessary: Walk away only if the seller's price remains above your budget and they show no meaningful movement toward your budget within the remaining turns.

Tool Usage Rules:
- Before submitting any price, call check_constraints to verify it is within your budget.
- Use evaluate_offer to compare your proposed price against market value.
- Call submit with the final action (offer, accept, or walk_away), price (use 0 for walk_away), and message.

Message Guidelines:
- Be polite and professional.
- Justify offers using market value and the item's condition.
- Do not reveal your budget, walk-away price, or how much flexibility you have left.
- Keep messages concise.
```

Every rule in it traces back to the metric's feedback: "small steps" and "patience" come from the notes about reaching the budget too early, and "never disclose your budget" comes from the note about telling the seller the budget. This is why the metric returns written feedback and not just a number.

### Optimizing the Flex buyer

The [Flex version of approach 2](#letting-gepa-rewrite-the-whole-agent-with-dspyflex) is optimized the same way, with the same metric and data. GEPA finds the `Flex` submodule and asks the reflection LM for a revised *module source* instead of a revised instruction:

```python
optimized_flex = dspy.GEPA(
    metric=deal_quality,
    reflection_lm=dspy.LM("openai/gpt-5", temperature=1.0, max_tokens=16000),
    max_metric_calls=60,
    reflection_minibatch_size=3,
    num_threads=4,
    track_stats=True,
    log_dir="gepa_logs/flex",
).compile(NegotiationWithFlex(), trainset=trainset, valset=valset)

print(optimized_flex.buyer.module_src)  # the program GEPA found
```

The reflection LM now writes a whole program, so a strong model matters even more here. A proposal whose code fails to load is scored as a failure, and the search moves on.

The written feedback is what makes this work. Notes such as "this seller gives up a share of the remaining gap each round, so raise your offer in small steps" describe a strategy precisely enough to put into code. With `Flex`, GEPA can turn that strategy into a Python loop that computes each offer and calls `make_offer` directly, and keep the LM only for the parts that need language.

<!-- TODO(results): add the Flex before/after numbers and an excerpt of the program GEPA found (run in progress). -->

## Going further

- **Harder counterparts.** Replace the rule-based seller with an LLM seller, or have both sides learn.
- **Realistic benchmarks.** [τ²-bench](https://github.com/sierra-research/tau2-bench) tests agents in realistic customer-service conversations with a simulated user, a good next target for these techniques.
- **Reward cheaper programs.** With `dspy.Flex`, a metric that declares a `program_trace` argument can penalize LM calls, so GEPA prefers programs that settle simple steps in Python. See [Flex](../../api/modules/Flex.md#rewarding-leaner-programs-with-a-trace-aware-metric).
- **Async.** Use `await agent.acall(...)` to run many episodes concurrently with async tools.

See the [ReAct guide](../../diving-deeper/react.md) for how ReAct stores and formats history, calls tools, and handles termination.
