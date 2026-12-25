"""graphs.py - networks of the experiments.

Synthetic: Barabasi-Albert (BA) and Watts-Strogatz (WS), oriented client -> server.
Real: LANL authentication graph (Kent 2015), edge u -> v if an account authenticated from u to v.

  orient_client_server     undirected -> directed (low degree -> high degree) + reciprocity rho
  make_ba, make_ws         synthetic graphs, oriented
  preprocess_lanl          auth.txt -> edge list (run locally, the file is ~70 GB uncompressed)
  load_lanl                edge list -> DiGraph
  reciprocity              fraction of edges whose reverse edge also exists
  entry_target_max_distance  entry/target pair at the maximal directed distance (BA, WS)
  lanl_entry_target        red-team entry point; target = reachable server with largest in-degree
  graph_stats              statistics of Table datasets_statistics
"""
import gzip
import numpy as np
import networkx as nx


# ----------------------------------------------------------------------------- synthetic
def orient_client_server(U: nx.Graph, rho: float, rng: np.random.Generator) -> nx.DiGraph:
    """Orient each edge from the lower- to the higher-degree endpoint (client -> server; ties at
    random), then add the reverse edge for a fraction rho of the edges (reciprocal services)."""
    G = nx.DiGraph()
    G.add_nodes_from(U.nodes)
    for u, v in sorted(U.edges()):                       # sorted: reproducible draws
        du, dv = U.degree(u), U.degree(v)
        if du > dv or (du == dv and rng.random() < 0.5):
            u, v = v, u
        G.add_edge(u, v)
        if rng.random() < rho:
            G.add_edge(v, u)
    return G


def make_ba(n: int = 1000, m: int = 3, rho: float = 0.0, seed: int = 0) -> nx.DiGraph:
    """Barabasi-Albert graph (scale-free), oriented client -> server."""
    rng = np.random.default_rng(seed)
    return orient_client_server(nx.barabasi_albert_graph(n, m, seed=seed), rho, rng)


def make_ws(n: int = 1000, k: int = 10, p: float = 0.1, rho: float = 0.0, seed: int = 0) -> nx.DiGraph:
    """Watts-Strogatz graph (small world, connected), oriented client -> server."""
    rng = np.random.default_rng(seed)
    return orient_client_server(nx.connected_watts_strogatz_graph(n, k, p, seed=seed), rho, rng)


def make_layered(K: int, width: int = 16, depth: int = 5, r: int = 3, lateral: float = 0.15,
                 skip: float = 0.05, seed: int = 0) -> nx.DiGraph:
    """Controlled family: entry 'e' -> `depth` layers of `width` nodes -> target 's', reached from
    exactly K nodes of the last layer (K = number of entries into the target). Each node has r
    successors in the next layer, a skip edge two layers ahead with probability 4*skip, and
    lateral edges within its layer (expected 4*lateral per node)."""
    rng = np.random.default_rng(seed)
    L = [["e"]] + [[f"L{i}_{j}" for j in range(width)] for i in range(1, depth + 1)]
    G = nx.DiGraph()
    G.add_nodes_from(v for layer in L for v in layer)
    G.add_node("s")
    for i in range(depth):
        for u in L[i]:
            for v in rng.choice(L[i + 1], size=min(r, width), replace=False):
                G.add_edge(u, v)
            if i + 2 <= depth and rng.random() < 4 * skip:
                G.add_edge(u, L[i + 2][rng.integers(width)])
    for i in range(1, depth + 1):
        for u in L[i]:
            for v in L[i]:
                if u != v and rng.random() < 4 * lateral / width:
                    G.add_edge(u, v)
    for u in rng.choice(L[depth], size=K, replace=False):
        G.add_edge(u, "s")
    return G


# ----------------------------------------------------------------------------- LANL
def preprocess_lanl(auth_path: str, out_path: str, max_seconds: int = None) -> int:
    """Stream auth.txt(.gz) and write the directed edge list 'src dst' (one line per distinct edge).

    auth.txt format: time,src_user,dst_user,src_computer,dst_computer,auth_type,logon_type,
                     auth_orientation,success
    Kept: successful events between two distinct computers ('?' excluded). max_seconds keeps only
    the events with time <= max_seconds (e.g. 86400 * 30 for the first 30 days).
    Returns the number of distinct edges.
    """
    opener = gzip.open if auth_path.endswith(".gz") else open
    edges = set()
    with opener(auth_path, "rt") as f:
        for line in f:
            t, _, _, src, dst, _, _, _, success = line.rstrip("\n").split(",")
            if max_seconds is not None and int(t) > max_seconds:
                break                                     # the file is sorted by time
            if success == "Success" and src != dst and "?" not in (src, dst):
                edges.add((src, dst))
    with open(out_path, "w") as f:
        for u, v in sorted(edges):
            f.write(f"{u} {v}\n")
    return len(edges)


def load_lanl(path: str) -> nx.DiGraph:
    """Directed LANL graph from the edge list written by preprocess_lanl."""
    return nx.read_edgelist(path, create_using=nx.DiGraph, nodetype=str)


def reciprocity(G: nx.DiGraph) -> float:
    """Fraction of edges u -> v such that v -> u also exists."""
    m = G.number_of_edges()
    return sum(G.has_edge(v, u) for u, v in G.edges()) / m if m else 0.0


# ----------------------------------------------------------------------------- entry / target
def entry_target_max_distance(G: nx.DiGraph, rng: np.random.Generator, k: int = 2):
    """Entry point and target: the pair at the largest directed distance sp(entry, target) among
    the pairs joined by at least k node-disjoint paths (k = 2: no single isolation can cut the
    entry from the target at the start, which avoids trivial games). Ties broken at random.

    Pass 1: one BFS per node gives the distances. Pass 2: the pairs at distance D, D-1, ... are
    tested (random order within a distance) until one qualifies. For k = 2 the test uses the
    dominator tree rooted at the entry (Menger): a non-adjacent target is joined by two
    node-disjoint paths iff no node other than the entry lies on every path, i.e. its immediate
    dominator is the entry. One dominator tree per entry, computed once and reused.
    """
    from networkx.algorithms.connectivity import local_node_connectivity
    nodes = sorted(G.nodes)
    dist = {u: nx.single_source_shortest_path_length(G, u) for u in nodes}
    D = max(max(dv.values()) for dv in dist.values())
    idom = {}
    for d in range(D, 1, -1):                      # distance >= 2: the target is not adjacent
        pairs = [(u, v) for u in nodes for v, x in dist[u].items() if x == d]
        for i in rng.permutation(len(pairs)):
            u, v = pairs[i]
            if k <= 1:
                return u, v, d
            if k == 2:
                if u not in idom:
                    idom[u] = nx.immediate_dominators(G, u)
                if idom[u][v] == u:
                    return u, v, d
            elif local_node_connectivity(G, u, v, cutoff=k) >= k:
                return u, v, d
    raise ValueError(f"No pair joined by {k} node-disjoint paths.")


def lanl_entry_target(G: nx.DiGraph, entry: str = "C17693"):
    """LANL: entry = host from which the red-team intrusion originates (redteam.txt: source of 701 of
    the 749 events, and of the first one); target = the host at the largest directed distance from
    the entry among those joined to it by at least two node-disjoint paths (same rule as BA/WS,
    with the entry fixed; dominator test, see entry_target_max_distance). Ties: smallest label."""
    dist = nx.single_source_shortest_path_length(G, entry)
    idom = nx.immediate_dominators(G, entry)
    ok = [v for v, d in dist.items() if d >= 2 and idom.get(v) == entry]
    if not ok:
        raise ValueError(f"No host joined to {entry} by two node-disjoint paths.")
    target = min(ok, key=lambda v: (-dist[v], v))
    return entry, target, dist[target]


# ----------------------------------------------------------------------------- statistics
def graph_stats(G: nx.DiGraph, n_sources: int = None, seed: int = 0) -> dict:
    """|V|, |E|, directed diameter D (largest finite distance), max in/out-degree, clustering
    (undirected), average directed path length (finite pairs), density, std of total degree,
    reciprocity. n_sources: number of BFS sources (None: all nodes; use a sample on LANL)."""
    nodes = sorted(G.nodes)
    if n_sources is not None and n_sources < len(nodes):
        rng = np.random.default_rng(seed)
        nodes = [nodes[i] for i in rng.choice(len(nodes), n_sources, replace=False)]
    D, total, count = 0, 0, 0
    for u in nodes:
        for v, d in nx.single_source_shortest_path_length(G, u).items():
            if d > 0:
                D, total, count = max(D, d), total + d, count + 1
    deg = np.array([d for _, d in G.degree()])
    return {"V": G.number_of_nodes(), "E": G.number_of_edges(), "D": D,
            "max_in": max(d for _, d in G.in_degree()), "max_out": max(d for _, d in G.out_degree()),
            "CC": nx.average_clustering(G.to_undirected()), "APL": total / count if count else 0.0,
            "density": nx.density(G), "SDD": float(deg.std()), "reciprocity": reciprocity(G)}


# ----------------------------------------------------------------------------- cache
def get_instance(name: str, seed: int = 0, cache_dir: str = "graphs_cache", rho: float = 0.0,
                 n: int = 1000, lanl_edges: str = "lanl_edges.txt", lanl_entry: str = "C17693"):
    """Graph, entry point and target of an experiment: built the first time, then loaded from cache.

    name: "BA", "WS", "LAYERED" or "LANL". For LAYERED, n is the number K of entries into sigma.
    BA/WS are generated with n nodes, the given seed and rho; LANL is read from
    the edge list written by preprocess_lanl (no seed). Returns (G, entry, target, distance).
    """
    import os, pickle
    tag = name if name.startswith("LANL") else f"{name}_n{n}_seed{seed}_rho{rho:g}"
    path = os.path.join(cache_dir, tag + ".pkl")

    if os.path.exists(path):                                   # already built: load it
        with open(path, "rb") as f:
            return pickle.load(f)

    # first time only: build, then save
    if name == "BA":
        G = make_ba(n=n, rho=rho, seed=seed)
        entry, target, dist = entry_target_max_distance(G, np.random.default_rng(seed))
    elif name == "WS":
        G = make_ws(n=n, rho=rho, seed=seed)
        entry, target, dist = entry_target_max_distance(G, np.random.default_rng(seed))
    elif name == "LAYERED":                                    # n = number of entries K into sigma
        G = make_layered(K=n, seed=seed)
        entry, target, dist = "e", "s", nx.shortest_path_length(G, "e", "s")
    elif name.startswith("LANL"):                       # "LANL" (rule (b)) or "LANL-<target host>"
        G = load_lanl(lanl_edges)
        if "-" in name:
            target = name.split("-", 1)[1]
            entry, dist = lanl_entry, nx.shortest_path_length(G, lanl_entry, target)
        else:
            entry, target, dist = lanl_entry_target(G, lanl_entry)
    else:
        raise ValueError(f"Unknown graph {name}")
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump((G, entry, target, dist), f)
    return G, entry, target, dist