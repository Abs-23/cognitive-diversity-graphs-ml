from src.graph_generator import generate_brain_graph
import networkx as nx
import matplotlib.pyplot as plt

# Loop through each persona and generate + plot the graph
for persona in ["Analyst", "Empathy", "Holistic", "Explorer", "AI_Reliant", "Visionary_Integrator"]:
    G = generate_brain_graph(persona, seed=42)
    print(f"{persona}: Nodes = {G.number_of_nodes()}, Edges = {G.number_of_edges()}")
    nx.draw_spring(G, node_size=20)
    plt.title(persona)
    plt.show()
