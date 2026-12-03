import math
from typing import List, Tuple
import numpy as np

from .attacks import AttackType, NodeProfile
from .config import SimConfig


class PureTrustManager:
    """Direct Trust (DT) + Indirect Trust (IT) -> Total Trust (TT) manager."""

    def __init__(self, cfg: SimConfig, adj: List[List[int]], profiles: List[NodeProfile]) -> None:
        self.cfg = cfg
        self.adj = adj
        self.profiles = profiles
        n = cfg.num_nodes

        self.weighted_sum = [[0.0] * n for _ in range(n)]
        self.weight_sum = [[0.0] * n for _ in range(n)]
        self.last_time = [[0.0] * n for _ in range(n)]
        self.count = [[0] * n for _ in range(n)]
        self.dt_mat = [[cfg.default_trust] * n for _ in range(n)]

        self.is_colluder = [p.attack_type == AttackType.COLLABORATIVE for p in profiles]
        self.collusion_group = [p.collusion_group for p in profiles]
        self.adj_arr = [np.asarray(nbrs, dtype=np.int32) for nbrs in adj]

    def record_interaction(self, requester_id: int, provider_id: int, rating: float, now: float) -> None:
        cnt = self.count[requester_id][provider_id]
        if cnt == 0:
            ws = rating
            wsum = 1.0
        else:
            dt = now - self.last_time[requester_id][provider_id]
            if dt < 0.0:
                dt = 0.0
            decay = math.pow(0.5, dt / self.cfg.dt_half_life) if self.cfg.dt_half_life > 0.0 else 1.0
            ws = self.weighted_sum[requester_id][provider_id] * decay + rating
            wsum = self.weight_sum[requester_id][provider_id] * decay + 1.0

        cnt += 1
        self.weighted_sum[requester_id][provider_id] = ws
        self.weight_sum[requester_id][provider_id] = wsum
        self.last_time[requester_id][provider_id] = now
        self.count[requester_id][provider_id] = cnt

        raw_dt = ws / wsum if wsum > 1e-15 else self.cfg.default_trust
        n_min = self.cfg.min_interactions_for_dt
        if n_min < 1:
            n_min = 1
        if cnt < n_min:
            alpha = cnt / float(n_min)
            dt_val = (1.0 - alpha) * self.cfg.default_trust + alpha * raw_dt
        else:
            dt_val = raw_dt
        if dt_val < 0.0:
            dt_val = 0.0
        elif dt_val > 1.0:
            dt_val = 1.0
        self.dt_mat[requester_id][provider_id] = dt_val

    def interaction_count(self, requester_id: int, provider_id: int) -> int:
        return self.count[requester_id][provider_id]

    def direct_trust(self, requester_id: int, provider_id: int, now: float = 0.0) -> float:
        return self.dt_mat[requester_id][provider_id]

    def indirect_trust(self, requester_id: int, target_id: int, now: float = 0.0) -> Tuple[float, int]:
        """Compute IT_i(j) from neighbors k of i, weighted by DT_i(k)."""
        dt_row_i = self.dt_mat[requester_id]
        th = self.cfg.it_recommender_threshold
        tgt_col = self.is_colluder[target_id]
        tgt_grp = self.collusion_group[target_id]
        fake_r = self.cfg.collusive_fake_rating

        weighted_rec = 0.0
        weight_total = 0.0
        used = 0

        for rec_id in self.adj[requester_id]:
            if rec_id == target_id:
                continue
            w = dt_row_i[rec_id]
            if w < th:
                continue

            if tgt_col and self.is_colluder[rec_id] and self.collusion_group[rec_id] == tgt_grp:
                rec_val = fake_r
            elif self.count[rec_id][target_id] > 0:
                rec_val = self.dt_mat[rec_id][target_id]
            else:
                continue

            weighted_rec += w * rec_val
            weight_total += w
            used += 1

        if used == 0 or weight_total <= 1e-12:
            return self.cfg.default_trust, 0

        it = weighted_rec / weight_total
        if it < 0.0:
            it = 0.0
        elif it > 1.0:
            it = 1.0
        return it, used

    def total_trust(self, requester_id: int, target_id: int, now: float = 0.0) -> Tuple[float, float, float, int]:
        """Return (TT, DT, IT, it_count)."""
        dt = self.dt_mat[requester_id][target_id]
        it, it_count = self.indirect_trust(requester_id, target_id, now)
        if it_count == 0:
            tt = dt
        else:
            w = self.cfg.w_dt
            tt = w * dt + (1.0 - w) * it
        if tt < 0.0:
            tt = 0.0
        elif tt > 1.0:
            tt = 1.0
        return tt, dt, it, it_count

    def total_trust_list(self, requester_id: int, neighbors: List[int]) -> List[float]:
        """Fast TT_i(j) list for all candidate neighbors of requester_id."""
        dt_row_i = self.dt_mat[requester_id]
        th = self.cfg.it_recommender_threshold
        w_dt = self.cfg.w_dt
        w_it = 1.0 - w_dt
        fake_r = self.cfg.collusive_fake_rating

        # Pre-filter trustworthy recommenders once for requester_id
        recs = [(k, dt_row_i[k]) for k in neighbors if dt_row_i[k] >= th]
        if not recs:
            return [dt_row_i[j] for j in neighbors]

        out: List[float] = []
        for j in neighbors:
            dt_ij = dt_row_i[j]
            tgt_col = self.is_colluder[j]
            tgt_grp = self.collusion_group[j]
            w_rec_sum = 0.0
            w_tot = 0.0
            for k, w_ik in recs:
                if k == j:
                    continue
                if tgt_col and self.is_colluder[k] and self.collusion_group[k] == tgt_grp:
                    val = fake_r
                elif self.count[k][j] > 0:
                    val = self.dt_mat[k][j]
                else:
                    continue
                w_rec_sum += w_ik * val
                w_tot += w_ik

            if w_tot <= 1e-12:
                tt = dt_ij
            else:
                it_ij = w_rec_sum / w_tot
                if it_ij < 0.0:
                    it_ij = 0.0
                elif it_ij > 1.0:
                    it_ij = 1.0
                tt = w_dt * dt_ij + w_it * it_ij
            out.append(tt)
        return out
