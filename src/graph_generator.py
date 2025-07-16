import networkx as nx
import random
from typing import Dict

# Define graph parameters for each persona
PERSONA_PARAMS: Dict[str, Dict[str, float]] = {
    "Analyst":    dict(n=120, k=6,  p=0.45),
    "Holistic":   dict(n=120, k=8,  p=0.10),
    "Empath":     dict(n=120, k=10, p=0.25),
    "Explorer":   dict(n=120, k=6,  p=0.60),
    "AI_Reliant": dict(n=120, k=4,  p=0.70),
}

def generate_brain_graph(persona: str, seed: int | None = None) -> nx.Graph:
    if persona not in PERSONA_PARAMS:
        raise ValueError(f"Unknown persona: {persona}")

    params = PERSONA_PARAMS[persona]
    G = nx.watts_strogatz_graph(**params, seed=seed)

    if persona == "AI_Reliant":
        edges = list(G.edges())
        num_remove = int(0.05 * len(edges))
        if num_remove > 0:
            edges_to_remove = random.sample(edges, num_remove)
            G.remove_edges_from(edges_to_remove)

    nx.set_node_attributes(G, {n: {"persona": persona} for n in G.nodes()})
    return G
