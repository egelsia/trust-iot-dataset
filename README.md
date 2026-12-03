# CS566 Trust Dataset Simulator

Lightweight Python discrete-event simulator for **Malicious Node Detection** in the CS 566 Deep Learning for Trust Management project.

It models a connected 100-node 2D IoT/IoV ad-hoc network using **Direct Trust (DT) + Indirect Trust (IT) → Total Trust (TT)**, generating Trust-IoV-style interaction sequences across 5 attack types (`sabotage`, `opportunistic`, `camouflage`, `collaborative`, `on_off`).

---

## Trust Model

1. **Direct Trust (`DT`)**: $O(1)$ time-decayed weighted average of observed ratings $r_{ij} = 0.7 \cdot \text{message\_quality} + 0.3 \cdot \text{timeliness}$ (half-life $30\text{ s}$), smoothed toward `0.5` for the first 3 interactions.
2. **Indirect Trust (`IT`)**: Weighted average of 1-hop neighbors' `DT_k(j)` recommendations, weighted by `DT_i(k)` (filtering recommenders with `DT_i(k) < 0.30`). Collaborative attackers inject fake high recommendations (`0.95`) for fellow colluders.
3. **Total Trust (`TT`)**: $TT_i(j) = 0.6 \cdot DT_i(j) + 0.4 \cdot IT_i(j)$ (falls back to `DT_i(j)` if no recommender has interacted with `j`).

---

## Node Behavior & Attack Models

* **Honest Nodes (70% by default):**
  * Execute queued tasks with natural capability $c_i \sim \text{clip}(\mathcal{N}(1.0, 0.08), 0.80, 1.25)$.
  * Produce normal message quality $\sim \text{clip}(\mathcal{N}(0.90, 0.05), 0.70, 1.00)$, except for transient network faults ($p_{\text{fault}} = 0.01$) yielding quality $\sim U(0.0, 0.40)$.
  * Timeliness is $1.0$ when `latency <= 2.0 s`, exponentially decayed ($\exp(-2.0 \cdot \text{lateness} / 2.0)$) up to `4.0 s`, and `0.0` on hard timeout (`> 4.0 s`).
  * Select providers via `epsilon_greedy` (`ε = 0.30` random exploration; otherwise uniform among neighbors within `0.03` of $\max TT_i(j)$).
  * Share honest `DT_k(j)` estimates when queried for `IT`.

* **Malicious Nodes (30% by default, random neighbor selection when acting as requester):**
  * When attacking an interaction (`is_attacking = 1`), `message_quality` $\sim U(0.0, 0.25)$ and `latency` $\sim U(0.08, 2.90)\text{ s}$.
  * **`sabotage` (ID `1`):** Attacks every incoming request (`attack_rate = 100%`).
  * **`opportunistic` (ID `2`):** Behaves honestly until `switch_time` (sampled per node in `[200, 500] s`), then attacks all subsequent requests.
  * **`camouflage` (ID `3`):** Behaves honestly with per-node probability `camouflage_honest_prob` (sampled in `[0.45, 0.75]`) and attacks otherwise.
  * **`collaborative` (ID `4`):** Split into `2` collusion groups; serves same-group colluders honestly, attacks all other requesters, and inflates `IT` recommendations to `0.95` for fellow group members.
  * **`on_off` (ID `5`):** Alternates periodically between honest and attacking phases every `100.0 s` (`200 s` full cycle) with a random per-node phase offset in `[0, 200) s`.

---

## Default Parameters & Thresholds

| Category | Parameter | Default Value | Description |
| :--- | :--- | :--- | :--- |
| **Network** | `num_nodes` / `malicious_ratio` | `100` / `0.30` | Total nodes and malicious fraction (`70` honest, `30` malicious) |
| **Topology** | `field` / `comm_range` / `min_neighbors` | `900×900 m` / `200 m` / `5` | Connected 2D unit-disc graph |
| **Workload** | `duration` / `request_interval` | `1000 s` (`CLI`) / `1.0 s` | Poisson request rate $\lambda = 1.0\text{ req/s}$ per node |
| **Tasks** | `mean_task_work` / `deadline` / `hard_timeout` | `0.55 s` (CV `0.30`) / `2.0 s` / `4.0 s` | Lognormal task size and deadline cutoffs |
| **Trust** | `default_trust` / `dt_half_life` / `min_interactions` | `0.50` / `30.0 s` / `3` | Initial prior, `DT` decay half-life, warm-up count |
| **Trust** | `w_dt` / `w_it` / `rating_quality_weight` | `0.60` / `0.40` / `0.70` | `TT` weights and `rating = 0.7·quality + 0.3·timeliness` |
| **IT Filter** | `it_recommender_threshold` | `0.30` | Minimum `DT_i(k)` required to accept neighbor `k`'s recommendation |
| **Features** | `freq_window` / `freq_rate_scale` / `exp_saturation_k` | `60.0 s` / `0.25` / `10.0` | Normalization constants for `frequency` and `experience` |
| **Selection** | `selection_mode` / `selection_epsilon` | `epsilon_greedy` / `0.30` | Provider selection policy during dataset generation |
| **Attacks** | `opportunistic_switch_range` | `[200.0, 500.0] s` | Per-node regime-switch threshold for `opportunistic` |
| **Attacks** | `camouflage_honest_prob_range` | `[0.45, 0.75]` | Per-node honest probability threshold for `camouflage` |
| **Attacks** | `on_off_period` / `collusion_groups` / `collusive_fake_rating` | `100.0 s` / `2` / `0.95` | `on_off` half-cycle, collusion rings, fake `IT` rating |
| **Baseline** | `tt_threshold` (`validate_dataset.py`) | `0.50` | Fixed threshold baseline predicting malicious when `TT < 0.50` |

---

## Dataset Schema (`data/interactions.csv`)

| Column | Description |
| :--- | :--- |
| `run_id`, `scenario`, `timestamp` | Simulation run ID, attack scenario, event time (s) |
| `requester_id`, `provider_id` | Trustor and trustee node IDs |
| `timeliness` | Deadline adherence in `[0, 1]` |
| `frequency` | Normalized recent interaction rate between `(requester, provider)` in `[0, 1]` |
| `experience` | Cumulative interaction maturity $N / (N + 10)$ in `[0, 1]` |
| `message_quality` | Observed service/message quality in `[0, 1]` |
| `rating`, `latency` | Composite interaction rating and service latency (s) |
| `dt_before`, `tt_before` | Pre-interaction `DT` and `TT` |
| `dt`, `it`, `tt`, `it_count` | Post-interaction `DT`, `IT`, `TT` (for fixed-threshold baseline) and recommender count |
| `interaction_count` | Cumulative interactions for `(requester, provider)` |
| `is_attacking` | Interaction-level ground truth (`1` if attacking in this interaction) |
| `is_malicious` | Node-level ground truth (`1` if `provider_id` is a malicious node) |
| `attack_type`, `attack_type_id` | `honest` (0), `sabotage` (1), `opportunistic` (2), `camouflage` (3), `collaborative` (4), `on_off` (5) |

---

## Quick Start

```bash
# 1. Run unit tests
python -m unittest discover -s tests -v

# 2. Generate dataset (~1.2M interactions across mixed + single-attack runs)
python generate_dataset.py

# 3. Validate dataset & inspect TT threshold baseline
python validate_dataset.py
```

### Example: Building LSTM/GRU Sliding Windows in Python

```python
import numpy as np
import pandas as pd

df = pd.read_csv("data/interactions.csv")
FEATURES = ["timeliness", "frequency", "experience", "message_quality"]
W = 10

X, y_node, y_step = [], [], []
for (run_id, prov_id), g in df.sort_values("timestamp").groupby(["run_id", "provider_id"]):
    vals = g[FEATURES].to_numpy(dtype=np.float32)
    mal = int(g["is_malicious"].iloc[0])
    atk = g["is_attacking"].to_numpy(dtype=np.int64)
    for i in range(W - 1, len(vals)):
        X.append(vals[i - W + 1 : i + 1])
        y_node.append(mal)
        y_step.append(int(atk[i]))
```
