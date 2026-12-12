"""Stage 3 — build the spatial graph the attention layers operate on.

The city is modelled as a directed graph:

    nodes  one per urban zone, carrying latitude, longitude and land-use type
    edges  origin -> destination, weighted by the mean observed OD flow

Weak connections are pruned: a pair whose average flow never exceeds
MIN_EDGE_FLOW contributes noise rather than signal, and dropping it keeps the
adjacency sparse enough for attention to be meaningful. An edge here does not
claim a road exists between two zones — it records that people regularly
travel between them, which is the relation the model needs.

Note on direction: the graph is derived from the *cleaned* data, so the graph
topology already reflects DTW filtering.

Input : dataset/zone_metadata.csv, dataset/od_cleaned.csv
Output: dataset/road_graph.pkl  (a pickled networkx.DiGraph)

Run from the project root:
    python -m ml_pipeline.graph_builder
"""

import pickle

import networkx as nx
import pandas as pd

from ml_pipeline import config


def build_graph() -> nx.DiGraph:
    """Construct and persist the zone graph."""
    config.require(config.ZONES_CSV, config.CLEAN_CSV)

    zones_df = pd.read_csv(config.ZONES_CSV)
    df = pd.read_csv(config.CLEAN_CSV)

    graph = nx.DiGraph()
    for _, row in zones_df.iterrows():
        graph.add_node(
            row['zone_id'],
            lat=row['lat'],
            lon=row['lon'],
            zone_type=row['type'],
        )

    print('Computing average OD flows for edges...')
    edge_flows = df.groupby(['origin_zone', 'dest_zone'])['od_flow'].mean().reset_index()
    significant = edge_flows[edge_flows['od_flow'] > config.MIN_EDGE_FLOW]

    for _, row in significant.iterrows():
        graph.add_edge(row['origin_zone'], row['dest_zone'], weight=float(row['od_flow']))

    with open(config.GRAPH_PKL, 'wb') as f:
        pickle.dump(graph, f)

    pruned = len(edge_flows) - len(significant)
    density = nx.density(graph)
    print('\nGraph built successfully.')
    print(f'  Nodes   : {graph.number_of_nodes()}')
    print(f'  Edges   : {graph.number_of_edges()} '
          f'({pruned} pruned below mean flow {config.MIN_EDGE_FLOW})')
    print(f'  Density : {density:.3f}')
    print(f'  Saved to: {config.GRAPH_PKL}')
    return graph


if __name__ == '__main__':
    build_graph()
