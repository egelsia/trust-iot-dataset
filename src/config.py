from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class SimConfig:
    """Configuration for pure DT + IT -> TT IoT/IoV trust dataset generation."""

    # Network & topology
    num_nodes: int = 100
    field_width: float = 900.0
    field_height: float = 900.0
    comm_range: float = 200.0
    min_neighbors: int = 5

    # Simulation timing & workload
    sim_duration: float = 1500.0
    request_interval: float = 1.0  # mean Poisson inter-arrival per node (s)
    mean_task_work: float = 0.55
    task_work_cv: float = 0.30
    deadline: float = 2.0
    hard_timeout_mult: float = 2.0
    late_beta: float = 2.0

    # Malicious node population
    malicious_ratio: float = 0.30
    # Either "mixed" or one of:
    # "sabotage", "opportunistic", "camouflage", "collaborative", "on_off"
    attack_scenario: str = "mixed"
    attack_mix_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "sabotage": 0.20,
            "opportunistic": 0.20,
            "camouflage": 0.20,
            "collaborative": 0.20,
            "on_off": 0.20,
        }
    )

    # Attack behavior parameters
    opportunistic_switch_range: Tuple[float, float] = (200.0, 500.0)
    camouflage_honest_prob_range: Tuple[float, float] = (0.45, 0.75)
    on_off_period: float = 100.0
    collusion_groups: int = 2
    collusive_fake_rating: float = 0.95

    # Service quality & noise
    network_fault_prob: float = 0.01
    honest_quality_mean: float = 0.90
    honest_quality_std: float = 0.05
    honest_quality_min: float = 0.70
    honest_quality_max: float = 1.00
    fault_quality_range: Tuple[float, float] = (0.0, 0.40)
    attack_quality_range: Tuple[float, float] = (0.0, 0.25)

    # Pure DT + IT -> TT parameters
    default_trust: float = 0.5
    dt_half_life: float = 30.0
    min_interactions_for_dt: int = 3
    w_dt: float = 0.60  # weight of DT when IT is available (IT gets 1 - w_dt)
    it_recommender_threshold: float = 0.30
    rating_quality_weight: float = 0.70  # r = w*quality + (1-w)*timeliness

    # Feature normalization constants (for Trust-IoV-style [0, 1] features)
    freq_window: float = 60.0        # lookback window (s) for interaction frequency
    freq_rate_scale: float = 0.25    # saturation scale for 1 - exp(-scale * count)
    exp_saturation_k: float = 10.0   # N / (N + K) experience saturation

    # Provider selection during simulation (avoids starving malicious nodes)
    selection_mode: str = "epsilon_greedy"  # "epsilon_greedy", "softmax", "uniform"
    selection_epsilon: float = 0.30
    softmax_temp: float = 0.15

    # Reproducibility
    seed: int = 42
