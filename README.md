# 🧠 Cognitive Diversity Graph Simulation

A machine learning project inspired by the idea that each of the 8.2 billion human brains functions as a unique cognitive universe. This project models different *thinking personas* using graph theory (via Watts–Strogatz networks), extracts cognitive network features, and classifies these personas using supervised machine learning — with SHAP explainability for deeper interpretation.

---

## 📌 Project Objective

Instead of randomly modeling graphs, we **engineered six cognitive personas**, each grounded in brain science and cognitive psychology. These were used to generate synthetic brain-like networks and test how well machine learning can classify them based on core features.

---

## 🧠 The 6 Personas

| Persona              | Key Network Trait             | Scientific Basis |
|----------------------|-------------------------------|------------------|
| Analyst              | High Degree Centrality        | Stanovich & West (2000) |
| Empath               | High Clustering Coefficient   | Decety & Jackson (2004) |
| Holistic Thinker     | High Modularity               | Nisbett et al. (2001) |
| Explorer             | High Betweenness Centrality   | DeYoung et al. (2009) |
| AI-Reliant           | Short Path + Low Clustering   | Noy et al. (2023) |
| Visionary Integrator | Balanced All Traits           | Takeuchi et al. (2011) |

---

## 🔁 Project Workflow

1. **Graph Generation**: Watts–Strogatz model with tuned `(k, p)` for each persona.
2. **Feature Extraction**: Clustering, density, path length, degree, modularity, centralities.
3. **Dataset Building**: Construct labeled feature vectors.
4. **Model Training**: Logistic Regression, Random Forest, SVM, XGBoost.
5. **Evaluation**: Accuracy, Confusion Matrix, SHAP Explanation.

---

## ⚙️ Features Used

- Average Clustering Coefficient
- Average Shortest Path Length
- Graph Density
- Mean Degree Centrality
- Mean Betweenness Centrality
- Louvain Modularity
- Rich Club Coefficient

These are **not random**: each is mapped to a *cognitive trait* and supported by brain science.

---

## 📊 Model Performance

All four ML models achieved **100% accuracy**, confirming clear class separability — a result of deliberate persona design and parameter tuning.

Confusion matrices and bar plots are available under `/data/graphs/`.

---

## 🧠 SHAP Interpretability

Used SHAP with **XGBoost** to analyze global and local feature importance.

- Global summary plots revealed that **Modularity** and **Clustering** were top contributors.
- Local SHAP plots highlight different dominant traits per persona.

---

## 🌍 Real-World Implications

This work is a *simulation scaffold* for how AI might later classify or simulate humans based on brain-like graphs — with applications in **personalized learning**, **adaptive robotics**, and **neural simulations**.

---

## 🚀 Future Scope

- Train on real fMRI datasets or connectome graphs.
- Simulate 100s of hybrid personas beyond fixed 6.
- Build brain-inspired AI that adapts to diverse cognitive reasoning.
- Use this framework in **human-AI co-evolution research**.

---

## 📁 Folder Structure

```
cognitive-diversity-graphs-ml/
├── data/                  # Processed CSVs and saved graph plots
├── models/                # Saved ML models (excluded via .gitignore)
├── src/                   # All scripts for generation, training, SHAP, etc.
├── .gitignore
├── README.md
└── requirements.txt
```


## 👤 Author

Siriki Sai Chandramouli Abhishek  
Master’s in Data Science, University of Massachusetts Dartmouth  
