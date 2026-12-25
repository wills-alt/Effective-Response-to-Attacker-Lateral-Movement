from graphs import preprocess_lanl
preprocess_lanl("LANL_graph/auth.txt.gz", "lanl_edges.txt", max_seconds=86400 * 30)