import networkx as nx
import community  # this is python-louvain package
import numpy as np

def extract_graph_features(G: nx.Graph) -> dict:
    """
    Extract key network features from a given graph.
    Returns a dictionary of feature_name: value pairs.
    """
    features = {}

    # Feature 1: Average Clustering Coefficient
    features["avg_clustering"] = nx.average_clustering(G)

    # Feature 2: Average Shortest Path Length
    try:
        features["avg_shortest_path_length"] = nx.average_shortest_path_length(G)
    except nx.NetworkXError:
        features["avg_shortest_path_length"] = np.nan  # Graph is disconnected

    # Feature 3: Mean Degree Centrality
    degree_centrality = nx.degree_centrality(G)
    features["mean_degree_centrality"] = np.mean(list(degree_centrality.values()))

    # Feature 4: Mean Betweenness Centrality
    betweenness_centrality = nx.betweenness_centrality(G)
    features["mean_betweenness_centrality"] = np.mean(list(betweenness_centrality.values()))

    # Feature 5: Modularity (using Louvain community detection)
    partition = community.best_partition(G)
    features["modularity"] = community.modularity(partition, G)

    # Feature 6: Rich-Club Coefficient (using top 10% degree nodes)
    rich_club_coeffs = nx.rich_club_coefficient(G, normalized=False)
    if len(rich_club_coeffs) > 0:
        features["rich_club_coefficient"] = max(rich_club_coeffs.values())
    else:
        features["rich_club_coefficient"] = np.nan

    # Feature 7: Density
    features["density"] = nx.density(G)

    return features
