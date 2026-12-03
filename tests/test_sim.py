import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.attacks import AttackType, NodeProfile, recommend_for_target, will_attack
from src.config import SimConfig
from src.simulator import run_simulation
from src.topology import generate_connected_topology
from src.trust import PureTrustManager


class TestPureTrustSim(unittest.TestCase):
    def test_topology_connected_and_min_degree(self) -> None:
        rng = np.random.default_rng(123)
        coords, adj, stats = generate_connected_topology(60, 900.0, 900.0, 200.0, 5, rng)
        self.assertEqual(coords.shape, (60, 2))
        self.assertGreaterEqual(stats["min_degree"], 5.0)
        self.assertEqual(len(adj), 60)

    def test_dt_it_tt_math(self) -> None:
        cfg = SimConfig(num_nodes=4, dt_half_life=30.0, min_interactions_for_dt=3, w_dt=0.6)
        adj = [[1, 2], [0, 2], [0, 1, 3], [2]]
        profiles = [
            NodeProfile(0, False, AttackType.HONEST),
            NodeProfile(1, False, AttackType.HONEST),
            NodeProfile(2, False, AttackType.HONEST),
            NodeProfile(3, False, AttackType.HONEST),
        ]
        tm = PureTrustManager(cfg, adj, profiles)
        # Before any interaction, TT falls back to default 0.5
        tt0, dt0, it0, it_cnt0 = tm.total_trust(0, 1, 10.0)
        self.assertAlmostEqual(tt0, 0.5)
        self.assertAlmostEqual(dt0, 0.5)
        self.assertEqual(it_cnt0, 0)

        # Node 0 interacts positively with node 2 (trusts recommender 2)
        for t in [1.0, 2.0, 3.0]:
            tm.record_interaction(0, 2, 0.9, t)
            tm.record_interaction(2, 1, 0.2, t)  # Node 2 had bad experiences with node 1
            tm.record_interaction(0, 1, 0.8, t)  # Node 0 saw 0.8 directly

        dt_0_1 = tm.direct_trust(0, 1, 3.0)
        it_0_1, cnt = tm.indirect_trust(0, 1, 3.0)
        tt_0_1, _, _, _ = tm.total_trust(0, 1, 3.0)
        self.assertEqual(cnt, 1)
        self.assertAlmostEqual(it_0_1, tm.direct_trust(2, 1, 3.0), places=6)
        self.assertAlmostEqual(tt_0_1, 0.6 * dt_0_1 + 0.4 * it_0_1, places=6)

    def test_attack_behaviors(self) -> None:
        rng = np.random.default_rng(7)
        cfg = SimConfig(collusive_fake_rating=0.95)
        honest_req = NodeProfile(0, False, AttackType.HONEST)
        sab = NodeProfile(1, True, AttackType.SABOTAGE)
        opp = NodeProfile(2, True, AttackType.OPPORTUNISTIC, switch_time=100.0)
        col_a = NodeProfile(3, True, AttackType.COLLABORATIVE, collusion_group=0)
        col_b = NodeProfile(4, True, AttackType.COLLABORATIVE, collusion_group=0)
        onoff = NodeProfile(5, True, AttackType.ON_OFF, on_off_period=50.0, on_off_phase=0.0)

        self.assertTrue(will_attack(sab, honest_req, 10.0, rng))
        self.assertFalse(will_attack(opp, honest_req, 50.0, rng))
        self.assertTrue(will_attack(opp, honest_req, 120.0, rng))
        self.assertTrue(will_attack(col_a, honest_req, 10.0, rng))
        self.assertFalse(will_attack(col_a, col_b, 10.0, rng))
        self.assertEqual(recommend_for_target(col_a, col_b, None, cfg), 0.95)
        self.assertFalse(will_attack(onoff, honest_req, 10.0, rng))
        self.assertTrue(will_attack(onoff, honest_req, 60.0, rng))

    def test_short_simulation_smoke(self) -> None:
        cfg = SimConfig(
            num_nodes=30,
            field_width=500.0,
            field_height=500.0,
            min_neighbors=3,
            sim_duration=60.0,
            attack_scenario="mixed",
            seed=99,
        )
        df, nodes, summary = run_simulation(cfg, run_id=0)
        self.assertGreater(len(df), 500)
        self.assertEqual(len(nodes), 30)
        self.assertFalse(df.isna().any().any())
        self.assertGreater(summary["attacking_interactions"], 0)


if __name__ == "__main__":
    unittest.main()
