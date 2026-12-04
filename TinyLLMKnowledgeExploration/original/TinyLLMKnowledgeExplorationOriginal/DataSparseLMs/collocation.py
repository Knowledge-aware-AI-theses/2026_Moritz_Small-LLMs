"""
02_build_colloc.py
Phase 1.2: Construct sentence-level entity Collocation Graph and run Leiden clustering.
Consumes: sentence_entities.parquet
"""

import os
import json
import pandas as pd
import networkx as nx
import igraph as ig
import leidenalg
from collections import defaultdict
from itertools import combinations
from tqdm import tqdm

OUTPUT_DIR = "./entity_extraction_output"

def main():
    sentence_parquet_path = os.path.join(OUTPUT_DIR, "sentence_entities.parquet")
    if not os.path.exists(sentence_parquet_path):
        raise FileNotFoundError(f"Run script 01_extract_entities.py first! Missing {sentence_parquet_path}")

    print("[+] Loading sentence-level entity parquet...")
    df_sentences = pd.read_parquet(sentence_parquet_path)

    edge_weights = defaultdict(int)

    print("[+] Computing sentence-level co-occurrences...")
    # Iterate over pre-segmented sentence entity lists
    for entities in tqdm(df_sentences["entities"], total=len(df_sentences)):
        # Deduplicate entities within the same sentence
        unique_ents = sorted(list(set(entities)))
        if len(unique_ents) > 1:
            for e1, e2 in combinations(unique_ents, 2):
                edge_weights[(e1, e2)] += 1

    print(f"[+] Total co-occurrence edges found: {len(edge_weights)}")

    # Build NetworkX Graph
    G_nx = nx.Graph()
    for (e1, e2), weight in edge_weights.items():
        G_nx.add_edge(e1, e2, weight=weight)

    # Convert to igraph for high-performance Leiden community detection
    nodes = list(G_nx.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    edges = [(node_to_idx[u], node_to_idx[v]) for u, v in G_nx.edges()]
    weights = [G_nx[u][v]["weight"] for u, v in G_nx.edges()]

    g_ig = ig.Graph(n=len(nodes), edges=edges, edge_attrs={'weight': weights})

    print("[+] Running Leiden Community Detection on Collocation Graph...")
    partition = leidenalg.find_partition(
        g_ig, 
        leidenalg.ModularityVertexPartition, 
        weights='weight'
    )

    node_community_map = {nodes[idx]: community for idx, community in enumerate(partition.membership)}
    
    # Save graph structure & metadata
    colloc_graph_data = {
        "nodes": nodes,
        "edges": [{"source": u, "target": v, "weight": d["weight"]} for u, v, d in G_nx.edges(data=True)],
        "communities": node_community_map,
        "num_components": nx.number_connected_components(G_nx)
    }

    out_file = os.path.join(OUTPUT_DIR, "collocation_graph.json")
    with open(out_file, "w") as f:
        json.dump(colloc_graph_data, f)

    print(f"[✓] Collocation Graph built successfully.")
    print(f"    - Unique Entity Nodes: {len(nodes)}")
    print(f"    - Edges: {G_nx.number_of_edges()}")
    print(f"    - Connected Components: {colloc_graph_data['num_components']}")
    print(f"    - Leiden Communities: {len(set(partition.membership))}")
    print(f"    - Output: {out_file}")

if __name__ == "__main__":
    main()