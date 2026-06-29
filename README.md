# 🔬 Glass Identification — ML Classification with Orange & Python

A complete machine learning pipeline for identifying types of glass based on chemical composition. The project covers exploratory data analysis, unsupervised clustering, and supervised classification using three algorithms, implemented in both **Orange Data Mining** and **Python (Jupyter)**.

---

## What This Project Does

Given a glass sample's chemical properties, the goal is to predict its **type** (e.g., building window, vehicle window, container, headlamp). This is a classic forensic science application — glass fragments found at crime scenes can be classified to assist investigations.

The pipeline covers:

1. **EDA & Preprocessing** — feature analysis, outlier detection (Isolation Forest, 5%), min-max normalization
2. **Visual analysis** — line plots, scatter plots, histograms, boxplots, correlation heatmap
3. **Hierarchical Clustering** — Average linkage, Euclidean distance, 4 cut-off experiments
4. **K-Means Clustering** — Silhouette scores for k = 2–10
5. **Artificial Neural Network** — 4 architecture experiments
6. **Random Forest** — 4 experiments
7. **Logistic Regression** — 4 experiments

---

## Dataset

**Source:** [UCI Machine Learning Repository — Glass Identification](https://archive.ics.uci.edu/dataset/42/glass+identification)  
**Creator:** B. German, Home Office Forensic Science Service, UK (1987)  
**License:** CC BY 4.0

| Property | Value |
|---|---|
| Instances | 214 |
| Features | 9 continuous chemical attributes |
| Target | `Type_of_glass` — 6 classes (class 4 absent) |
| Missing values | None |

### Features

| Feature | Description | Unit |
|---|---|---|
| RI | Refractive index | — |
| Na | Sodium | wt% oxide |
| Mg | Magnesium | wt% oxide |
| Al | Aluminum | wt% oxide |
| Si | Silicon | wt% oxide |
| K | Potassium | wt% oxide |
| Ca | Calcium | wt% oxide |
| Ba | Barium | wt% oxide |
| Fe | Iron | wt% oxide |

> **Note:** The dataset is imbalanced — classes 1 and 2 dominate, while classes 5 and 6 are very rare.

---

## Repository Structure

```
Glass-Identification-Dataset/
├── Code/
│   ├── Team_22_AI_project.ipynb           # Full preprocessing + EDA (all 9 features)
│   ├── Team_22_AI_project_6_features.ipynb # Analysis with 6 selected features
│   └── Team_22_AI_project_9_features.ipynb # Analysis with all 9 features
|   └── Final_-_Team_22.ows   # Orange Data Mining workflow
├── Dataset/
│   ├── glass.data      # Raw dataset (CSV-like, 214 rows)
│   ├── glass.names     # Dataset description and attribute info
│   ├── glass.tag       # Tag file
│   └── Index           # UCI index file
└── Report/
    └── TEAM_22_AI_REPORT.pdf # Full assignment report (70 pages)
```

---

## Requirements

### Python (Jupyter notebooks)

```bash
pip install ucimlrepo pandas matplotlib scikit-learn seaborn scipy
```

The notebooks fetch the dataset automatically via `ucimlrepo`. No manual download needed.

### Orange Data Mining (`.ows` workflow)

Download and install [Orange](https://orangedatamining.com/) (free, open-source).  
Then open `Orange/Final_-_Team_22.ows` directly in Orange.

---

## How to Run

### Python notebooks

```bash
jupyter notebook Code/Team_22_AI_project.ipynb
```

All three notebooks auto-fetch data from UCI on first run. To use the local `glass.data` file instead, replace the `fetch_ucirepo` cell with:

```python
import pandas as pd
cols = ['ID', 'RI', 'Na', 'Mg', 'Al', 'Si', 'K', 'Ca', 'Ba', 'Fe', 'Type_of_glass']
df = pd.read_csv('Dataset/glass.data', names=cols).drop('ID', axis=1)
```

### Orange workflow

1. Open Orange
2. File → Open → select `Orange/Final_-_Team_22.ows`
3. Load `Dataset/glass.data` via the File widget

---

## Orange Workflow Overview

The `.ows` file includes the following pipeline:

```
File → Data Table → Continuize
                 → Box Plot
                 → Feature Statistics
                 → Outliers (Isolation Forest, 5%)
                     → Normalized Data Table → K-Means → Silhouette Plot
                                             → Distances → Hierarchical Clustering
                                             → Data Sampler
                                                 → Logistic Regression  ┐
                                                 → Random Forest        ├→ Test and Score
                                                 → Neural Network       ┘
```
