import networkx as nx
import random
from typing import Dict

# Define graph parameters for each persona
PERSONA_PARAMS: Dict[str, Dict[str, float]] = {
    "Analyst":              dict(n=120, k=14,  p=0.25),
    "Holistic":             dict(n=120, k=12, p=0.05),
    "Empathy":              dict(n=120, k=16, p=0.10),
    "Explorer":             dict(n=120, k=8,  p=0.55),
    "AI_Reliant":           dict(n=120, k=10, p=0.95),
    "Visionary_Integrator": dict(n=120, k=10, p=0.30),
}

def generate_brain_graph(persona: str, seed: int | None = None) -> nx.Graph:
    if persona not in PERSONA_PARAMS:
        raise ValueError(f"Unknown persona: {persona}")

    params = PERSONA_PARAMS[persona]
    G = nx.watts_strogatz_graph(**params, seed=seed)

    # Simulate reduced cognitive effort in AI-reliant persona
    if persona == "AI_Reliant":
        edges = list(G.edges())
        num_remove = int(0.02 * len(edges))
        if num_remove > 0:
            edges_to_remove = random.sample(edges, num_remove)
            G.remove_edges_from(edges_to_remove)

    nx.set_node_attributes(G, {n: {"persona": persona} for n in G.nodes()})
    return G
