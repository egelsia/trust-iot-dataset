from collections import deque
from typing import Dict, List, Tuple
import numpy as np


def generate_connected_topology(
    num_nodes: int,
    field_width: float,
    field_height: float,
    comm_range: float,
    min_neighbors: int,
    rng: np.random.Generator,
    max_attempts: int = 10000,
) -> Tuple[np.ndarray, List[List[int]], Dict[str, float]]:
    """Generate a connected 2D unit-disc graph where every node has >= min_neighbors."""
    r2 = comm_range * comm_range

    for attempt in range(1, max_attempts + 1):
        xs = rng.uniform(0.0, field_width, size=num_nodes)
        ys = rng.uniform(0.0, field_height, size=num_nodes)
        coords = np.column_stack([xs, ys])

        dx = xs[:, None] - xs[None, :]
        dy = ys[:, None] - ys[None, :]
        dist2 = dx * dx + dy * dy
        adj_mat = (dist2 <= r2) & (~np.eye(num_nodes, dtype=bool))
        degrees = adj_mat.sum(axis=1)

        if int(degrees.min()) < min_neighbors:
            continue

        adj = [np.flatnonzero(adj_mat[i]).tolist() for i in range(num_nodes)]

        # BFS connectivity check
        visited = [False] * num_nodes
        visited[0] = True
        q = deque([0])
        visited_count = 1
        while q:
            u = q.popleft()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    visited_count += 1
                    q.append(v)

        if visited_count == num_nodes:
            stats = {
                "attempts": float(attempt),
                "min_degree": float(degrees.min()),
                "max_degree": float(degrees.max()),
                "mean_degree": float(degrees.mean()),
            }
            return coords, adj, stats

    raise RuntimeError(
        f"Failed to generate connected topology with min_neighbors={min_neighbors} "
        f"within {max_attempts} attempts."
    )
