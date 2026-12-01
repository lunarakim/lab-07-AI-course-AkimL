# JUSTIFICATION — which route, and why

**Short answer.** If a shop pays a delivery fee and can know its daily demand from past sales, I recommend **value iteration**. On my fee shop (K = 300) it finds the exact best result with zero days of experience. At the same time, the best order-up-to rule loses 1,896.2 tenge. If we cannot build a demand model, but we have a simulator, **Q-learning** is the second best choice: with 100,000 simulated days it got close to the best result (only 34.4 tenge difference on average). The **order-up-to sweep** is good enough only for a shop without a delivery fee.

All numbers below are from my own run of `lab07_three_routes.ipynb` (saved with outputs and in `results.json`). If I do not say otherwise: γ = 0.95, start stock is 5, and I used the same ten seeds (0–9). For Q-learning I used the default step rule (α = 0.5 going down as α / (1 + n / 50), ε = 0.2; I did not change them). "Lecture shop" means K = 0; "fee shop" means K = 300 tenge for one delivery.

## 1. What was held identical

- **Value iteration.** My `bellman_backup` calculates `Q(s, a) = R(s, a) + γ Σ_s' P(s' | s, a) V(s')` for the whole table at one time (`reward + gamma * einsum('ast,t->sa', p_next, v)`). It passed all three tests in `check_bellman_backup`. On the lecture shop it finished after 386 sweeps (25,476 state-action backups, 0 days of experience). The score was 8,460.2 tenge and the rule was "order up to 4 when stock ≤ 3". This is the same as the best order-up-to level in Part 1 (level 4, 8,460.2). This is a good check: with no fee, the best policy is an order-up-to rule.
- **Q-learning.** `epsilon_greedy` picks a random order *only from the orders that fit* (`mask[s]`) with probability ε. Otherwise, it picks the allowed order with the biggest `Q`. Illegal orders are never chosen. `q_update` moves one value towards `r + γ max_{a'} Q(s', a')`, where max is taken only from legal orders. On the last day of a 100-day episode, the update still looks ahead from `s'`, because the 100-day limit is just a cut, not the real end of the shop. Both functions passed `check_q_learning`. One run (seed 0, 100,000 days, lecture shop) got regret 0.0 and the exact same policy as value iteration.
- **Order-up-to sweep.** This was already given in the code; it picked level 4 on every seed and on both shops.
- **Same conditions.** I compared all three routes on the same shop, same γ, same scoring rule (`score_policy`, which is exact and has no noise) and the same ten seeds (Part 3 and Part 4b).

## 2. Why each route behaves as it does

- **Value iteration** uses the Bellman optimality operator. Because γ < 1, this operator works like a *contraction*: every sweep makes the biggest error in V smaller by at least γ = 0.95. So V goes to the one best V\*, and the greedy policy of V\* is the best one. That is why its score *is* the real optimum here. The downside: it needs the full model (`P` and `R`) and updates every state-action pair on every sweep. Here the table is small (11 × 11), so it is very fast (0.03 s per run on the fee shop), but if there are many states and actions, the table becomes too big.
- **Q-learning** finds the same point from *samples*, without knowing the model. Each update changes the expected s' to just one real day that happened, so each step has noise. It reaches Q\* if every legal state-action pair is tried many times (this is why we use ε-greedy exploration) and if step sizes get smaller, but not too fast (Σα = ∞, Σα² < ∞). The decaying step α / (1 + n / 50) works like 1/n, which is good for both rules. A constant α does not work like this, which is why the README says a constant α gets *worse* with more days. Q-learning is off-policy: it learns the best greedy policy while acting ε-greedily.
- **The order-up-to sweep** does not learn values at all. It just checks a small *group* of rules (11 rules of "top up to S") using simulation. If the best policy is inside this group, it finds it; if not, even many days will not help. This is a **bias** problem (wrong group of rules), not variance (too few days). A delivery fee makes it expensive to order every day, so the best policy becomes an (s, S) policy: "order only when stock is low, then fill up to S". This rule is *outside* the order-up-to group.

So the three routes trade **information** for **samples**: value iteration uses full information (the model) and no samples; Q-learning uses no model and many samples; the sweep uses samples and a strict guess about how the rule looks.

## 3. What was measured

**Why K = 300.** Part 4a shows that the regret of the best order-up-to rule grows when the fee grows: 0.0, 54.3, 352.1, 983.3, 1,896.2 and 2,864.5 tenge at K = 0, 50, 100, 200, 300, 400. When K = 300, the best policy is "order up to 6 when stock ≤ 1". This is clearly an (s, S) policy and very different from the order-up-to rule. I picked 300 instead of 100 (from template) or 200 (from README) to test the routes when delivery is expensive and the difference between methods is big.

**Lecture shop (K = 0, Part 3).**

| route | score mean | sd | regret mean | env steps | backups | sec/run |
|---|---|---|---|---|---|---|
| order-up-to sweep | 8,460.2 | 0.0 | 0.0 | 33,000 | 0 | 0.62 |
| value iteration | 8,460.2 | 0.0 | 0.0 | 0 | 25,476 | 0.06 |
| Q-learning (100,000 days) | 8,421.0 | 41.5 | 39.2 | 100,000 | 100,000 | 4.29 |

All three methods get (or almost get) the best score. Q-learning's average regret of 39.2 is close to its spread across seeds (sd 41.5, worst seed 8,341.5). So on this shop the routes are almost the same: with no fee, the simple sweep is enough.

**Fee shop (K = 300, Part 4b).**

| route | score mean | sd | regret mean | env steps | backups | sec/run |
|---|---|---|---|---|---|---|
| order-up-to sweep | 3,393.2 | 0.0 | 1,896.2 | 33,000 | 0 | 0.66 |
| value iteration | 5,289.4 | 0.0 | 0.0 | 0 | 24,618 | 0.03 |
| Q-learning (100,000 days) | 5,255.0 | 51.1 | 34.4 | 100,000 | 100,000 | 4.06 |

Here the difference is very clear: the sweep's regret (1,896.2) is much bigger than Q-learning's whole spread (sd 51.1, worst seed scored 5,126.0; in Part 4c its worst regret at 100,000 days is 163.5). The sweep has sd 0.0 because it chooses level 4 on every seed: its error comes from bias, not noise, just like I explained in §2.

**Same number of days (K = 300, Part 4c, regret in tenge, ten seeds).**

| days | Q-learning mean | Q-learning sd | Q-learning max | sweep days used | sweep mean | sweep max |
|---|---|---|---|---|---|---|
| 1,000 | 749.4 | 438.9 | 1,506.4 | 2,200 | 1,973.0 | 2,434.2 |
| 3,000 | 367.9 | 322.0 | 1,122.5 | 2,200 | 1,973.0 | 2,434.2 |
| 10,000 | 302.5 | 337.0 | 958.3 | 9,900 | 1,919.3 | 2,126.4 |
| 30,000 | 79.2 | 60.1 | 194.8 | 29,700 | 1,896.2 | 1,896.2 |
| 100,000 | 34.4 | 51.1 | 163.5 | 99,000 | 1,896.2 | 1,896.2 |

Q-learning has a lower average regret than the sweep for **every** day budget. Even its worst seed is better than the sweep's average. The sweep stops getting better at 1,896.2 (it finds its best rule, but that rule has the wrong shape). Q-learning gets better when it has more days, but with few days its spread is very big (sd 438.9 at 1,000 days), so we cannot trust one short run.

## 4. The choice, and what would reverse it

**Recommendation: value iteration, for a shop manager who pays a delivery fee and can estimate daily demand from past sales.**

1. **It gives the exact best score** on both shops (regret 0.0). Meanwhile, the sweep loses 1,896.2 tenge on the fee shop and Q-learning still loses 34.4 on average after 100,000 days.
2. **It needs zero days of experience.** The README says that 100,000 days in a real shop is about 274 years. Q-learning's results in 4c are all from a simulator; with a small number of days, its result is bad and unstable (mean regret 749.4, worst 1,506.4 at 1,000 days).
3. **A simulator good enough for Q-learning is already a model.** To build a simulator, you must know the demand and costs. If you know them, you can already write `P` and `R` and solve the problem directly. Q-learning is only better when you can collect day samples, but cannot write down the math model.
4. **It is very fast here**: 0.03 s per run on the fee shop, while one Q-learning run takes 4.06 s.

**Second choice: Q-learning**, for a manager who has a simulator (or huge history of data) but no exact math model, and pays a delivery fee. **The sweep** is a good choice only when there is no fee: then the best rule is an order-up-to rule (Part 3), and "fill the shelf up to 4" is the easiest rule for shop workers to use.

**What would change my choice.**
- **No fee (K = 0):** the sweep works just as well as value iteration (both get 8,460.2) and is easier to explain.
- **Demand is unknown or changes over time:** then the model would be wrong, and value iteration would solve the wrong problem. A learning method that updates from real days would be better.
- **A much bigger shop** (many items, big storage): the table `P` would be too big to build and calculate, so a sample-based method would be the only option.
  
## 5. What this comparison cannot settle

- **Only ten seeds.** The spread numbers (sd, min, max) are from only ten runs per method. Q-learning results with few days (sd 438.9 at 1,000 days) might look different with more seeds.
- **Q-learning was not tuned.** I used default α = 0.5, half-life 50, and ε = 0.2. Different settings could make Q-learning better or worse, so my test does not show Q-learning at its absolute best.
- **We assume the model is right.** The "best score" used to calculate regret comes from the same model that value iteration uses. If real demand is different from the model (the riskiest assumption in my DECOMPOSITION.md), value iteration could lose its advantage. This lab cannot check that because the simulator and the model are the exact same shop.
- **One extreme case.** K = 300 is bigger than the profit from selling one item (200 tenge), so delivery here is very expensive. With smaller fees (Part 4a: 54.3 tenge at K = 50), the sweep loses very little.
- **One start stock and one γ.** All numbers are for start stock 5 and γ = 0.95.
- **Run times** (sec/run) are from one Colab session and are just rough estimates.
- **Fake shop.** Prices, demand, and fees are made up; I did not use real shop data.

## 6. AI-use declaration

I used **Claude** to understand the assignment—first to get the general idea of what I needed to do. After that, Claude gave me advice on what, how, and where to fill in the code. I also sent screenshots of the notebook outputs when the results or values were not clear to me. This work was done in collaboration with an AI tool.
