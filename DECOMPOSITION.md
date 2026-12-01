# DECOMPOSITION — the task in named parts, before any code


**The task:** *Given the shop, obtain an ordering policy by each of three routes
(order-up-to sweep, value iteration, Q-learning), score all three by one rule, see what changes when one
condition of the shop changes, and recommend one route in writing.*


## 1. The subproblems

(Dimension: Subproblem Identification and Boundaries.)
| # | Subproblem | What it does | Who writes it |
|---|---|---|---|
| S1 | **Shop and scoring rule** | Sets up the shop (stock from 0 to 10, valid orders, customer demand, prices, fee K) as a math model `P`, `R` and as a day-by-day simulator. It evaluates any policy by calculating the exact expected discounted reward starting from stock 5 with γ = 0.95, and also finds the regret. | given |
| S2 | **Order-up-to sweep** | Tests every rule like "always fill the shelf up to level S" in the simulator and picks the best S. | given |
| S3a | **Bellman backup** | Takes a value vector `V` and computes the one-step lookahead `Q(s, a)` using the shop model. | me |
| S3b | **Value-iteration driver** | Repeats S3a, updates `V(s) = max_a Q(s, a)` for valid orders, stops when `V` stops changing, and gives the greedy policy. | given |
| S4a | **ε-greedy choice** | Looks at `Q` and current stock, then picks a random valid order with probability ε, or the best valid order otherwise. | me |
| S4b | **Q-learning update** | Takes one day's experience `(s, a, r, s')` and updates one value `Q(s, a)` closer to `r + γ max Q(s', ·)`. | me |
| S4c | **Q-learning driver** | Simulates the days, resets the shop every 100 days (just cutting the time, not ending the shop), passes the decreasing step size to S4a/S4b, and returns the greedy policy. | given |
| S5 | **Controlled comparison** | Runs S2, S3, and S4 on the same shop, same γ, same scoring rule, and the same 10 random seeds. Makes a table with score, regret, spread (sd, min, max) and cost (env steps, backups, time in seconds). | given, I run it |
| S6 | **Change one condition** | Checks how far the best order-up-to rule is from the optimal result for different delivery fees, picks one fee K > 0, and runs S5 again with this K. | I choose K |
| S7 | **Equal budget of days** | Gives both the sweep and Q-learning the exact same number of days (from 1,000 to 100,000) with fee K and compares their regret. | given, I run it |
| S8 | **Record** | Saves all numbers from S5–S7 into `results.json` and notes if anything is missing. | given |
| S9 | **Decide and justify** | Recommends one method for a specific type of shop manager, based on the numbers from S5–S7 and how each method works. Also explains what could change this decision and what our tests cannot prove. | me (JUSTIFICATION.md) |

**Completeness check.** Every part of the main task matches one subproblem:
"find a policy by three methods" → S2, S3, S4; "evaluate by one rule" → S1 (used for all); "compare" → S5;
"change one condition" → S6, S7; "recommend in writing" → S9; "save the numbers" → S8.
No subproblem is repeated in two rows, and every row has a clear job, so anyone reading this can see that nothing is forgotten.

**Why not fewer parts.** S3a and S3b could be combined into one "value iteration" part, and S4a/S4b/S4c into one "Q-learning" part. I kept them separate because different people write them and we test them differently: the parts I write (S3a, S4a, S4b) are simple functions that can be tested by themselves (`check_bellman_backup`, `check_q_learning`), while the driver functions handle the loops, counters, and stopping rules. Scoring (S1) is separate from the methods so that no method can evaluate itself. S6 and S7 are separate because S6 changes the *shop* rules while S7 changes the *day budget*; putting them together would change two things at the same time.

## 2. Inputs, outputs and data flow

(Dimension: Specification of Inputs, Outputs and Data Flow.)

Notation: `nS = 11` stock levels (0..10), `nA = 11` order sizes (0..10), "valid" = the order fits on the shelf.

| # | Inputs | Outputs |
|---|---|---|
| S1 | `ShopParams` (shelf size, price, unit cost, holding and shortage cost, demand probabilities, start stock 5, horizon 100, `order_fixed_cost` K ≥ 0); γ = 0.95 | `p_next` (nA, nS, nS), each row sums to 1; `reward` (nS, nA); `mask` (nS, nA) bool; simulator `step(s, a, rng) → (r, s')`; `score_policy(shop, policy, γ) → float` (tenge); regret = optimum − score |
| S2 | shop, γ, number of episodes, seed | policy (order-up-to S*), the best S*, env steps used |
| S3a | `p_next`, `reward`, `mask`, `v` (nS,), γ | `q` (nS, nA) = `reward + γ · Σ_s' p_next[a, s, s'] · v[s']`; invalid orders are ignored |
| S3b | shop, γ, S3a | policy (nS → order), number of sweeps, number of backups, 0 env steps, score |
| S4a | `q` (nS, nA) with −∞ for invalid orders, state `s`, ε, `mask`, `rng` | one valid order `a` (int) |
| S4b | `q`, `s`, `a`, `r`, `s'`, α, γ, `mask` | nothing; updates `q[s, a]` directly, other values stay the same |
| S4c | shop, γ, number of days, seed, S4a, S4b, α = 0.5, half-life 50, ε = 0.2 | policy, env steps, backups, score |
| S5 | shop, γ, S3a, S4a, S4b, days for Q-learning, ten seeds | table: for each method mean / sd / min / max score, mean regret, env steps, backups, sec/run |
| S6 | list of fees; chosen K | for each fee: optimum, best order-up-to score and level, regret; then the S5 table using fee K |
| S7 | shop with fee K, budgets of days, ten seeds | for each budget: Q-learning regret mean / sd / max, sweep days used and regret mean / max |
| S8 | results from S5–S7 | `results.json` |
| S9 | S5–S7 tables, `results.json` | JUSTIFICATION.md |

**Data flow (in the order it runs).**
S1 shop + scoring ──► P, R, mask ──► S3a ⇄ S3b ──► VI policy ──┐
        │                                                       │
        ├──► simulator ──► S2 sweep ──────────► sweep policy ───┼──► S1 score_policy ──► scores
        │                                                       │          │
        └──► simulator ──► S4c ⇄ S4a, S4b ────► Q policy ───────┘          ▼
                                                      VI score = optimum ──► regret of each route
S5 (fee 0) ──► S6 (fee K) ──► S7 (budgets at K) ──► S8 results.json ──► S9 JUSTIFICATION.md

1. S1 creates the shop for a specific fee K.
2. Each method gets only the information it is allowed to see (S3 gets the math model; S2 and S4 only use the simulator) and gives back a policy.
3. Every policy is tested using the *same* `score_policy` function from S1. The VI score is the best possible (optimum); regret = optimum − score.
4. S5 runs this on the basic shop from the lecture (K = 0), S6 runs it with the chosen K, and S7 tests different day budgets at fee K.
5. S8 saves all the numbers; S9 writes the final report using only those numbers.

**Wrong input or unusable result.**
- S3a, S4a, and S4b are tested on small examples first; if any test fails, the rest of the code will not run.
- S3b: if `V` does not stabilize before the max number of sweeps, we mark the policy as not converged and do not use it as the optimum.
- If any method chooses an invalid order (one that does not fit on the shelf), the policy is wrong and we do not score it.
- S4a must never pick an order outside `mask[s]`, even when exploring randomly or when two actions in `q[s]` have the same value.
- If the difference between two methods is smaller than the random variation across seeds, S9 will say "no clear difference yet" instead of calling one a winner.
- If someone picks K = 0 in S6, it is not allowed because the shop condition must actually change.

## 3. Constraints, assumptions and the reason for the split

(Dimension: Constraints, Assumptions and Justification of the Split.)

**Constraints.**
- All methods: same shop, same γ = 0.95, same scoring rule (S1), and the same 10 seeds for methods that use randomness. (S2, S3, S4, S5)
- S3 can see the model `P`, `R` but cannot simulate days; S2 and S4 can simulate days but cannot see `P`, `R`. (This is the main difference between the methods.)
- S4a and S4b can only see what happens in one single day: `s, a, r, s'`.
- Use only `numpy`, run in Colab in about 1 minute, no GPU, no external APIs. (all)
- S6: K > 0, picked from our test table, with a clear reason why. S7: same number of days for both simulator methods; the sweep needs at least 2,200 days to run.
- Every number in S9 must come from my own notebook run, clearly mentioning the shop (K), seeds, and days used.

**Assumptions.**

| Assumption | Matters for |
|---|---|
| Customer demand each day is independent and always follows the same known probability distribution. | S1, S3 (the math model is exact), S4 (the simulator acts just like the real shop) |
| The shop runs forever; γ = 0.95 means tomorrow's money is worth 95% of today's; stopping at 100 days just cuts the episode short. | S1 scoring, S3b, S4c (still looks ahead on day 100) |
| Starting stock is always 5, and we measure the score from there. | S1, all comparisons |
| Prices, costs, and the delivery fee do not change and are known. | S1, S6 |
| 10 random seeds are enough to see how much the results vary. | S5, S7, S9 |
| The default α, half-life, and ε for Q-learning work okay without extra tuning. | S4c, S7 |
| Simulated days cost nothing, while real-world days are expensive (100,000 days is about 274 years). | S7, S9 |

**Why this split.** Dividing the task this way matches what we need for a fair comparison: one common scoring rule (S1), separate parts for each method based on *what data they can use*, then experiments (S5–S7) that only change one variable at a time, and finally the written decision (S9). The functions I write are small and independent, so I can test each one separately, and a bug in one method will not break the others or change how scores are calculated.

**Rejected alternative: split by route, end to end.** We could make three completely separate pipelines ("sweep: build + run + test", "VI: build + run + test", "Q-learning: build + run + test"), where each one checks its own score. I decided not to do this because each method would measure itself differently (sweep by average simulation reward, Q-learning by its own Q-values, VI by `V`). That would make it impossible to compare them fairly, and we would have to write the fee change and budget tests three times. Using one shared scorer and shared tests keeps things fair and avoids repeating code.

**Most dangerous assumption.** Assuming that we know the exact demand distribution and that it never changes. If this is wrong, value iteration will find the best policy for the *wrong* shop, and the simulator used by sweep and Q-learning will also be wrong. Then, what we call the "optimum" to measure regret would not actually be the best result in real life.
