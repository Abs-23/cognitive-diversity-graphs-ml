import sys
sys.path.append("..")  # To import from src/

from src.graph_generator import generate_brain_graph
from src.extract_features import extract_graph_features

# Generate one graph for 'Analyst'
G = generate_brain_graph("Analyst", seed=42)

# Extract features
features = extract_graph_features(G)

# Print the features nicely
for k, v in features.items():
    print(f"{k}: {v}")
