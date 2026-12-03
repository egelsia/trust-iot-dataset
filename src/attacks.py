from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional
import numpy as np

from .config import SimConfig


class AttackType(str, Enum):
    HONEST = "honest"
    SABOTAGE = "sabotage"
    OPPORTUNISTIC = "opportunistic"
    CAMOUFLAGE = "camouflage"
    COLLABORATIVE = "collaborative"
    ON_OFF = "on_off"


ATTACK_TYPE_TO_ID: Dict[AttackType, int] = {
    AttackType.HONEST: 0,
    AttackType.SABOTAGE: 1,
    AttackType.OPPORTUNISTIC: 2,
    AttackType.CAMOUFLAGE: 3,
    AttackType.COLLABORATIVE: 4,
    AttackType.ON_OFF: 5,
}


@dataclass
class NodeProfile:
    node_id: int
    is_malicious: bool
    attack_type: AttackType
    collusion_group: int = -1
    switch_time: float = 300.0
    camouflage_honest_prob: float = 0.6
    on_off_period: float = 100.0
    on_off_phase: float = 0.0
    capability: float = 1.0  # slight natural heterogeneity around 1.0


def assign_node_profiles(cfg: SimConfig, rng: np.random.Generator) -> List[NodeProfile]:
    """Assign honest/malicious roles and per-node attack parameters."""
    n = cfg.num_nodes
    num_mal = int(round(n * cfg.malicious_ratio))
    mal_indices = set(rng.choice(n, size=num_mal, replace=False).tolist()) if num_mal > 0 else set()

    scenario = cfg.attack_scenario.lower()
    valid_attacks = [
        AttackType.SABOTAGE.value,
        AttackType.OPPORTUNISTIC.value,
        AttackType.CAMOUFLAGE.value,
        AttackType.COLLABORATIVE.value,
        AttackType.ON_OFF.value,
    ]

    if scenario != "mixed" and scenario not in valid_attacks:
        raise ValueError(f"Unknown attack_scenario='{cfg.attack_scenario}'. Expected 'mixed' or one of {valid_attacks}")

    if scenario == "mixed":
        keys = [k for k in valid_attacks if cfg.attack_mix_weights.get(k, 0.0) > 0.0]
        probs = np.array([cfg.attack_mix_weights[k] for k in keys], dtype=float)
        probs /= probs.sum()
        chosen_attacks = rng.choice(keys, size=num_mal, p=probs).tolist() if num_mal > 0 else []
    else:
        chosen_attacks = [scenario] * num_mal

    profiles: List[NodeProfile] = []
    mal_cursor = 0
    collab_counter = 0

    for i in range(n):
        cap = float(np.clip(rng.normal(1.0, 0.08), 0.80, 1.25))
        if i not in mal_indices:
            profiles.append(NodeProfile(node_id=i, is_malicious=False, attack_type=AttackType.HONEST, capability=cap))
            continue

        atk = AttackType(chosen_attacks[mal_cursor])
        mal_cursor += 1

        switch_t = float(rng.uniform(*cfg.opportunistic_switch_range))
        camo_p = float(rng.uniform(*cfg.camouflage_honest_prob_range))
        phase = float(rng.uniform(0.0, 2.0 * cfg.on_off_period))
        cgroup = -1
        if atk == AttackType.COLLABORATIVE:
            cgroup = collab_counter % max(1, cfg.collusion_groups)
            collab_counter += 1

        profiles.append(
            NodeProfile(
                node_id=i,
                is_malicious=True,
                attack_type=atk,
                collusion_group=cgroup,
                switch_time=switch_t,
                camouflage_honest_prob=camo_p,
                on_off_period=cfg.on_off_period,
                on_off_phase=phase,
                capability=cap,
            )
        )

    return profiles


def will_attack(
    provider: NodeProfile,
    requester: NodeProfile,
    now: float,
    rng: np.random.Generator,
) -> bool:
    """Determine whether `provider` attacks `requester` in this interaction at time `now`."""
    if not provider.is_malicious:
        return False

    atk = provider.attack_type
    if atk == AttackType.SABOTAGE:
        return True
    if atk == AttackType.OPPORTUNISTIC:
        return now >= provider.switch_time
    if atk == AttackType.CAMOUFLAGE:
        return bool(rng.random() >= provider.camouflage_honest_prob)
    if atk == AttackType.COLLABORATIVE:
        # Colluders serve fellow colluders honestly, attack all others (honest nodes)
        same_group = (
            requester.is_malicious
            and requester.attack_type == AttackType.COLLABORATIVE
            and requester.collusion_group == provider.collusion_group
        )
        return not same_group
    if atk == AttackType.ON_OFF:
        cycle = (now + provider.on_off_phase) % (2.0 * provider.on_off_period)
        return cycle >= provider.on_off_period

    return False


def recommend_for_target(
    recommender: NodeProfile,
    target: NodeProfile,
    honest_dt_estimate: Optional[float],
    cfg: SimConfig,
) -> Optional[float]:
    """Return recommendation value recommender -> target for Indirect Trust (IT).

    Without bad-mouthing:
    - Honest nodes (and non-collusive attackers) share their genuine DT estimate if they have interacted.
    - Collaborative attackers inflate recommendations for fellow colluders even without prior interaction.
    """
    if recommender.attack_type == AttackType.COLLABORATIVE:
        same_group = (
            target.is_malicious
            and target.attack_type == AttackType.COLLABORATIVE
            and target.collusion_group == recommender.collusion_group
        )
        if same_group:
            return cfg.collusive_fake_rating
    return honest_dt_estimate
