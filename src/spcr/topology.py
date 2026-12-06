from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import List, Sequence, Set, Tuple

import networkx as nx
import numpy as np
from numpy.random import Generator

from .models import Edge, Triplet


def gen_er(n: int, mean_degree: float, rng: Generator) -> np.ndarray:
    probability = float(mean_degree) / float(max(n - 1, 1))
    upper = rng.random((n, n)) < probability
    upper = np.triu(upper, 1)
    return (upper | upper.T).astype(int)


def gen_ba(n: int, mean_degree: float, rng: Generator) -> np.ndarray:
    m_attach = max(1, int(round(mean_degree / 2.0)))
    m_attach = min(m_attach, n - 1)
    m0 = min(max(m_attach + 1, 2), n)
    adjacency = np.zeros((n, n), dtype=int)
    for i in range(m0):
        for j in range(i + 1, m0):
            adjacency[i, j] = adjacency[j, i] = 1
    degree = adjacency.sum(axis=0).astype(float)
    for new_node in range(m0, n):
        probabilities = degree[:new_node].copy()
        if float(probabilities.sum()) <= 0.0:
            probabilities.fill(1.0)
        probabilities /= probabilities.sum()
        chosen = rng.choice(new_node, size=min(m_attach, new_node), replace=False, p=probabilities)
        for old_node in np.atleast_1d(chosen):
            j = int(old_node)
            adjacency[new_node, j] = adjacency[j, new_node] = 1
        degree[new_node] = adjacency[new_node].sum()
        degree[np.atleast_1d(chosen)] += 1.0
    np.fill_diagonal(adjacency, 0)
    return adjacency


def gen_ws(
    n: int,
    mean_degree: float,
    rng: Generator,
    rewire_prob: float = 0.10,
) -> np.ndarray:
    k_degree = max(2, int(round(mean_degree)))
    if k_degree % 2 != 0:
        k_degree += 1
    max_even = n - 1 if (n - 1) % 2 == 0 else n - 2
    k_degree = min(k_degree, max_even)
    if k_degree < 2:
        raise ValueError("n太小，无法生成有效WS网络。")
    nx_seed = int(rng.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32))
    graph = nx.watts_strogatz_graph(
        n,
        k_degree,
        p=float(np.clip(rewire_prob, 0.0, 1.0)),
        seed=nx_seed,
    )
    adjacency = nx.to_numpy_array(graph, dtype=int)
    np.fill_diagonal(adjacency, 0)
    return adjacency


def gen_karate(n: int, rng: Generator) -> np.ndarray:
    """Return the native 34-node Zachary Karate Club topology."""
    if n != 34:
        raise ValueError("KARATE topology uses its native size n=34.")
    graph = nx.karate_club_graph()
    # Karate Club stores interaction counts as edge weights.  The present
    # reconstruction model evaluates an unweighted topology, so retain the
    # observed connectivity and explicitly discard those counts.
    adjacency = (nx.to_numpy_array(graph, weight=None) > 0).astype(int)
    np.fill_diagonal(adjacency, 0)
    return adjacency


def _graph_adjacency(graph: nx.Graph) -> np.ndarray:
    """Convert an observed graph to a binary, relabelled adjacency matrix."""
    graph = nx.Graph(graph)
    graph.remove_edges_from(nx.selfloop_edges(graph))
    graph = nx.convert_node_labels_to_integers(graph, ordering="sorted")
    return (nx.to_numpy_array(graph, dtype=float, weight=None) > 0).astype(int)


def gen_dolphins(data_dir: str) -> np.ndarray:
    path = Path(data_dir) / "dolphins.gml"
    if not path.exists():
        raise FileNotFoundError(f"Dolphins data file not found: {path}")
    return _graph_adjacency(nx.read_gml(path))


def _read_hgf(path: Path) -> List[Tuple[int, ...]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"Empty hypergraph file: {path}")
    edges: List[Tuple[int, ...]] = []
    for line in lines[1:]:
        vertices = [
            int(match.group(1)) - 1
            for match in re.finditer(r"(\d+)\s*=", line)
        ]
        if len(vertices) >= 2:
            edges.append(tuple(sorted(set(vertices))))
    return edges


def gen_dblp(n: int, data_dir: str) -> Tuple[np.ndarray, Set[Triplet]]:
    """Build a deterministic DBLP co-authorship sub-hypergraph.

    The source HGF contains author sets for papers. Pairwise co-authorships
    form A2, while source hyperedges of exactly three authors form E3. A
    connected N-node subgraph is selected from the largest 3-author component.
    """
    path = Path(data_dir) / "dblp.hgf"
    if not path.exists():
        raise FileNotFoundError(f"DBLP HGF data file not found: {path}")
    hyperedges = _read_hgf(path)
    triples = [edge for edge in hyperedges if len(edge) == 3]
    triple_graph = nx.Graph()
    for i, j, k in triples:
        triple_graph.add_edges_from(((i, j), (i, k), (j, k)))
    if not triple_graph:
        raise ValueError("DBLP HGF contains no three-author hyperedges.")
    component = max(nx.connected_components(triple_graph), key=len)
    graph = triple_graph.subgraph(component).copy()
    start = max(graph.nodes, key=lambda node: graph.degree(node))
    selected = {start}
    frontier = [start]
    while frontier and len(selected) < n:
        node = frontier.pop(0)
        neighbors = sorted(graph.neighbors(node), key=lambda value: graph.degree(value), reverse=True)
        for neighbor in neighbors:
            if neighbor not in selected:
                selected.add(neighbor)
                frontier.append(neighbor)
                if len(selected) >= n:
                    break
    if len(selected) < n:
        raise ValueError(f"DBLP 3-author component has only {len(selected)} nodes; need {n}.")
    selected = set(sorted(selected)[:n])
    relabel = {node: index for index, node in enumerate(sorted(selected))}
    adjacency = np.zeros((n, n), dtype=int)
    for edge in hyperedges:
        observed_nodes = sorted(set(edge).intersection(selected))
        if len(observed_nodes) >= 2:
            for i, j in itertools.combinations(observed_nodes, 2):
                adjacency[relabel[i], relabel[j]] = 1
                adjacency[relabel[j], relabel[i]] = 1
    triplet_set = {
        frozenset(relabel[node] for node in edge)
        for edge in triples
        if set(edge).issubset(selected)
    }
    return adjacency, triplet_set


def gen_hospital_3(data_dir: str) -> Tuple[np.ndarray, Set[Triplet]]:
    """Build a three-uniform event topology from Hospital-Lyon contacts.

    Events with exactly two participants define the observed pair background.
    Events with exactly three participants define the three-order ground truth.
    Larger events are deliberately excluded instead of being decomposed into
    artificial triplets.
    """
    path = Path(data_dir) / "hospital-lyon.json"
    if not path.exists():
        raise FileNotFoundError(f"Hospital-Lyon data file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodes = sorted({str(item["node"]) for item in payload.get("nodes", [])})
    if not nodes:
        raise ValueError("Hospital-Lyon contains no nodes.")
    relabel = {node: index for index, node in enumerate(nodes)}
    event_nodes = {}
    for incidence in payload.get("incidences", []):
        event_id = str(incidence["edge"])
        node_id = str(incidence["node"])
        if node_id in relabel:
            event_nodes.setdefault(event_id, set()).add(relabel[node_id])

    pair_edges = set()
    triplet_set: Set[Triplet] = set()
    for participants in event_nodes.values():
        if len(participants) == 2:
            pair_edges.add(tuple(sorted(participants)))
        elif len(participants) == 3:
            triplet_set.add(frozenset(participants))

    adjacency = np.zeros((len(nodes), len(nodes)), dtype=int)
    for i, j in pair_edges:
        adjacency[i, j] = adjacency[j, i] = 1
    return adjacency, triplet_set


def gen_high_school_3(n: int, data_dir: str) -> Tuple[np.ndarray, Set[Triplet]]:
    """Build a deterministic N-node native event subhypergraph.

    The source contact-high-school data has 327 nodes.  For a controlled
    N=100 experiment, retain the nodes with the largest participation in
    observed three-person events, breaking ties by total event participation.
    Only source events wholly contained in the selected node set are kept.
    """
    path = Path(data_dir) / "contact-high-school.json"
    if not path.exists():
        raise FileNotFoundError(f"High-school data file not found: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    event_nodes = {}
    for incidence in payload.get("incidences", []):
        event_id = str(incidence["edge"])
        event_nodes.setdefault(event_id, set()).add(str(incidence["node"]))
    all_nodes = sorted({node for participants in event_nodes.values() for node in participants})
    if n > len(all_nodes):
        raise ValueError(f"High-school data has only {len(all_nodes)} nodes; need {n}.")
    three_degree = {
        node: sum(node in participants for participants in event_nodes.values() if len(participants) == 3)
        for node in all_nodes
    }
    total_degree = {
        node: sum(node in participants for participants in event_nodes.values())
        for node in all_nodes
    }
    selected = set(sorted(
        all_nodes,
        key=lambda node: (-three_degree[node], -total_degree[node], node),
    )[:n])
    relabel = {node: index for index, node in enumerate(sorted(selected))}
    pair_edges = set()
    triplet_set: Set[Triplet] = set()
    for participants in event_nodes.values():
        if not participants.issubset(selected):
            continue
        observed = sorted(relabel[node] for node in participants)
        if len(observed) == 2:
            pair_edges.add(tuple(observed))
        elif len(observed) == 3:
            triplet_set.add(frozenset(observed))
    adjacency = np.zeros((n, n), dtype=int)
    for i, j in pair_edges:
        adjacency[i, j] = adjacency[j, i] = 1
    return adjacency, triplet_set


def sample_triplets(
    candidates: Sequence[Tuple[int, int, int]],
    count: int,
    rng: Generator,
) -> Set[Triplet]:
    if count <= 0 or not candidates:
        return set()
    count = min(count, len(candidates))
    indices = np.atleast_1d(rng.choice(len(candidates), size=count, replace=False))
    return {frozenset(candidates[int(index)]) for index in indices}


def generate_ground_truth(
    topology: str,
    n: int,
    mean_degree: float,
    e3_edge_ratio: float,
    rho3: float,
    rng: Generator,
    free_triplet_fraction: float = 0.0,
    ws_rewire_prob: float = 0.10,
    topology_data_dir: str = "",
) -> Tuple[np.ndarray, Set[Triplet]]:
    topology = topology.upper()
    if topology == "ER":
        adjacency = gen_er(n, mean_degree, rng)
    elif topology == "BA":
        adjacency = gen_ba(n, mean_degree, rng)
    elif topology == "WS":
        adjacency = gen_ws(
            n,
            mean_degree,
            rng,
            rewire_prob=ws_rewire_prob,
        )
    elif topology == "KARATE":
        adjacency = gen_karate(n, rng)
    elif topology == "DOLPHINS":
        adjacency = gen_dolphins(topology_data_dir)
    elif topology == "DBLP":
        return gen_dblp(n, topology_data_dir)
    elif topology == "HOSPITAL_3":
        return gen_hospital_3(topology_data_dir)
    elif topology == "HIGH_SCHOOL_3":
        return gen_high_school_3(n, topology_data_dir)
    else:
        raise ValueError("unsupported topology")

    if topology == "DOLPHINS":
        n = adjacency.shape[0]

    dependent: List[Tuple[int, int, int]] = []
    independent: List[Tuple[int, int, int]] = []
    free: List[Tuple[int, int, int]] = []
    for i, j, k in itertools.combinations(range(n), 3):
        support = int(adjacency[i, j]) + int(adjacency[i, k]) + int(adjacency[j, k])
        if support == 3:
            dependent.append((i, j, k))
        elif support == 2:
            independent.append((i, j, k))
        else:
            free.append((i, j, k))

    n_edges = int(adjacency.sum() // 2)
    target_total = max(1, int(round(e3_edge_ratio * n_edges)))
    target_total = min(target_total, len(dependent) + len(independent) + len(free))
    desired_free = int(round(free_triplet_fraction * target_total))
    remaining = target_total - desired_free
    desired_independent = int(round(rho3 * remaining))
    desired_dependent = remaining - desired_independent

    counts = {
        "free": min(desired_free, len(free)),
        "independent": min(desired_independent, len(independent)),
        "dependent": min(desired_dependent, len(dependent)),
    }
    deficit = target_total - sum(counts.values())
    for name, pool in (("free", free), ("independent", independent), ("dependent", dependent)):
        if deficit <= 0:
            break
        extra = min(deficit, len(pool) - counts[name])
        counts[name] += extra
        deficit -= extra

    selected = sample_triplets(free, counts["free"], rng)
    selected |= sample_triplets(independent, counts["independent"], rng)
    selected |= sample_triplets(dependent, counts["dependent"], rng)
    return adjacency, selected


def triplet_array(triplets: Set[Triplet]) -> np.ndarray:
    rows = [tuple(sorted(int(value) for value in triplet)) for triplet in triplets]
    return np.asarray(sorted(rows), dtype=int) if rows else np.empty((0, 3), dtype=int)


def adjacency_from_edges(n: int, edges: np.ndarray) -> np.ndarray:
    adjacency = np.zeros((n, n), dtype=int)
    for i, j in np.asarray(edges, dtype=int):
        adjacency[i, j] = adjacency[j, i] = 1
    return adjacency


def edge_set(adjacency: np.ndarray) -> Set[Edge]:
    n = adjacency.shape[0]
    return {(i, j) for i in range(n) for j in range(i + 1, n) if adjacency[i, j] == 1}


def topology_statistics(adjacency: np.ndarray, triplets: np.ndarray) -> dict:
    degree = adjacency.sum(axis=1).astype(float)
    mean_degree = float(np.mean(degree)) if degree.size else 0.0
    return {
        "nodes": int(adjacency.shape[0]),
        "edges": int(adjacency.sum() // 2),
        "triplets": int(len(triplets)),
        "mean_degree": mean_degree,
        "degree_std": float(np.std(degree)),
        "degree_cv": float(np.std(degree) / mean_degree) if mean_degree > 0 else 0.0,
        "min_degree": int(np.min(degree)) if degree.size else 0,
        "max_degree": int(np.max(degree)) if degree.size else 0,
    }
