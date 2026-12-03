from collections import deque
import heapq
import math
from typing import Any, Deque, Dict, List, Tuple
import numpy as np
import pandas as pd

from .attacks import ATTACK_TYPE_TO_ID, NodeProfile, assign_node_profiles, will_attack
from .config import SimConfig
from .topology import generate_connected_topology
from .trust import PureTrustManager


def _sample_lognormal_work(mean: float, cv: float, rng: np.random.Generator) -> float:
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - 0.5 * sigma2
    return max(0.05, float(math.exp(rng.normal(mu, sigma))))


def _select_provider(
    req_id: int,
    neighbors: List[int],
    is_req_malicious: bool,
    trust: PureTrustManager,
    now: float,
    cfg: SimConfig,
    rng: np.random.Generator,
) -> int:
    if len(neighbors) == 1:
        return neighbors[0]

    # Malicious requesters or explicit uniform mode pick uniformly among 1-hop neighbors
    if is_req_malicious or cfg.selection_mode == "uniform":
        return neighbors[int(rng.integers(len(neighbors)))]

    if cfg.selection_mode == "epsilon_greedy":
        if rng.random() < cfg.selection_epsilon:
            return neighbors[int(rng.integers(len(neighbors)))]
        scores = trust.total_trust_list(req_id, neighbors)
        max_s = max(scores)
        cutoff = max_s - 0.03
        top_nodes = [nid for nid, s in zip(neighbors, scores) if s >= cutoff]
        return top_nodes[int(rng.integers(len(top_nodes)))]

    if cfg.selection_mode == "softmax":
        scores = np.asarray(trust.total_trust_list(req_id, neighbors), dtype=float)
        temp = max(1e-3, cfg.softmax_temp)
        logits = (scores - scores.max()) / temp
        probs = np.exp(logits)
        probs /= probs.sum()
        chosen_pos = int(rng.choice(len(neighbors), p=probs))
        return neighbors[chosen_pos]

    raise ValueError(f"Unsupported selection_mode: {cfg.selection_mode}")


def run_simulation(cfg: SimConfig, run_id: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run a single event-driven pure DT+IT+TT IoT/IoV simulation and return DataFrames.

    Returns:
        interactions_df: Time-ordered interaction dataset.
        nodes_df: Per-node ground truth and topology metadata.
        summary: Run summary dictionary.
    """
    rng = np.random.default_rng(cfg.seed)

    coords, adj, topo_stats = generate_connected_topology(
        num_nodes=cfg.num_nodes,
        field_width=cfg.field_width,
        field_height=cfg.field_height,
        comm_range=cfg.comm_range,
        min_neighbors=cfg.min_neighbors,
        rng=rng,
    )
    profiles: List[NodeProfile] = assign_node_profiles(cfg, rng)
    trust = PureTrustManager(cfg, adj, profiles)

    # Lightweight per-provider queue busy-until tracker
    busy_until = np.zeros(cfg.num_nodes, dtype=float)
    # Pairwise sliding timestamp window for `frequency` feature
    pair_recent_times: List[Dict[int, Deque[float]]] = [{} for _ in range(cfg.num_nodes)]

    # Event heap: (event_time, tie_seq, requester_id)
    heap: List[Tuple[float, int, int]] = []
    seq = 0
    for i in range(cfg.num_nodes):
        t0 = float(rng.uniform(0.05, cfg.request_interval))
        heapq.heappush(heap, (t0, seq, i))
        seq += 1

    rows: List[Tuple[Any, ...]] = []

    while heap:
        now, _, req_id = heapq.heappop(heap)
        if now > cfg.sim_duration:
            break

        # Schedule next request for this node
        next_t = now + float(rng.exponential(cfg.request_interval))
        if next_t <= cfg.sim_duration:
            heapq.heappush(heap, (next_t, seq, req_id))
            seq += 1

        neighbors = adj[req_id]
        if not neighbors:
            continue

        req_prof = profiles[req_id]
        prov_id = _select_provider(req_id, neighbors, req_prof.is_malicious, trust, now, cfg, rng)
        prov_prof = profiles[prov_id]

        # Service execution & attack behavior
        attacking = will_attack(prov_prof, req_prof, now, rng)
        work = _sample_lognormal_work(cfg.mean_task_work, cfg.task_work_cv, rng)

        if attacking:
            message_quality = float(rng.uniform(*cfg.attack_quality_range))
            # Attackers may respond quickly with corrupted results or stall/drop
            latency = float(rng.uniform(0.08, 1.45 * cfg.deadline))
            if latency <= cfg.deadline:
                timeliness = 1.0
            else:
                timeliness = math.exp(-cfg.late_beta * (latency - cfg.deadline) / cfg.deadline)
        else:
            if rng.random() < cfg.network_fault_prob:
                message_quality = float(rng.uniform(*cfg.fault_quality_range))
            else:
                message_quality = float(
                    np.clip(
                        rng.normal(cfg.honest_quality_mean, cfg.honest_quality_std),
                        cfg.honest_quality_min,
                        cfg.honest_quality_max,
                    )
                )

            start_t = max(now, float(busy_until[prov_id]))
            exec_t = work / prov_prof.capability
            finish_t = start_t + exec_t
            hard_cutoff = now + cfg.hard_timeout_mult * cfg.deadline
            if finish_t > hard_cutoff:
                latency = hard_cutoff - now
                timeliness = 0.0
                busy_until[prov_id] = max(float(busy_until[prov_id]), hard_cutoff)
            else:
                latency = finish_t - now
                busy_until[prov_id] = finish_t
                if latency <= cfg.deadline:
                    timeliness = 1.0
                else:
                    timeliness = math.exp(-cfg.late_beta * (latency - cfg.deadline) / cfg.deadline)

        # Update pairwise frequency window
        dq = pair_recent_times[req_id].get(prov_id)
        if dq is None:
            dq = deque()
            pair_recent_times[req_id][prov_id] = dq
        cutoff = now - cfg.freq_window
        while dq and dq[0] < cutoff:
            dq.popleft()
        dq.append(now)
        frequency = 1.0 - math.exp(-cfg.freq_rate_scale * len(dq))

        # Pre-update trust snapshot
        dt_before = trust.direct_trust(req_id, prov_id, now)
        it, it_count = trust.indirect_trust(req_id, prov_id, now)
        tt_before = dt_before if it_count == 0 else (cfg.w_dt * dt_before + (1.0 - cfg.w_dt) * it)
        tt_before = min(1.0, max(0.0, tt_before))

        # Rating & trust update
        rating = cfg.rating_quality_weight * message_quality + (1.0 - cfg.rating_quality_weight) * timeliness
        trust.record_interaction(req_id, prov_id, rating, now)
        dt = trust.direct_trust(req_id, prov_id, now)
        tt = dt if it_count == 0 else (cfg.w_dt * dt + (1.0 - cfg.w_dt) * it)
        tt = min(1.0, max(0.0, tt))

        icount = trust.interaction_count(req_id, prov_id)
        experience = icount / (icount + cfg.exp_saturation_k)

        rows.append(
            (
                run_id,
                cfg.attack_scenario,
                round(now, 4),
                req_id,
                prov_id,
                round(timeliness, 6),
                round(frequency, 6),
                round(experience, 6),
                round(message_quality, 6),
                round(rating, 6),
                round(latency, 6),
                round(dt_before, 6),
                round(tt_before, 6),
                round(dt, 6),
                round(it, 6),
                round(tt, 6),
                it_count,
                icount,
                1 if attacking else 0,
                1 if prov_prof.is_malicious else 0,
                prov_prof.attack_type.value,
                ATTACK_TYPE_TO_ID[prov_prof.attack_type],
            )
        )

    columns = [
        "run_id",
        "scenario",
        "timestamp",
        "requester_id",
        "provider_id",
        "timeliness",
        "frequency",
        "experience",
        "message_quality",
        "rating",
        "latency",
        "dt_before",
        "tt_before",
        "dt",
        "it",
        "tt",
        "it_count",
        "interaction_count",
        "is_attacking",
        "is_malicious",
        "attack_type",
        "attack_type_id",
    ]
    interactions_df = pd.DataFrame(rows, columns=columns)

    node_rows = [
        {
            "run_id": run_id,
            "scenario": cfg.attack_scenario,
            "node_id": p.node_id,
            "x": round(float(coords[p.node_id, 0]), 3),
            "y": round(float(coords[p.node_id, 1]), 3),
            "degree": len(adj[p.node_id]),
            "is_malicious": int(p.is_malicious),
            "attack_type": p.attack_type.value,
            "attack_type_id": ATTACK_TYPE_TO_ID[p.attack_type],
            "collusion_group": p.collusion_group,
            "switch_time": round(p.switch_time, 3),
            "camouflage_honest_prob": round(p.camouflage_honest_prob, 4),
            "on_off_phase": round(p.on_off_phase, 3),
            "capability": round(p.capability, 4),
        }
        for p in profiles
    ]
    nodes_df = pd.DataFrame(node_rows)

    summary = {
        "run_id": run_id,
        "scenario": cfg.attack_scenario,
        "seed": cfg.seed,
        "num_interactions": len(interactions_df),
        "malicious_interactions": int(interactions_df["is_malicious"].sum()),
        "attacking_interactions": int(interactions_df["is_attacking"].sum()),
        "topology": topo_stats,
    }
    return interactions_df, nodes_df, summary
