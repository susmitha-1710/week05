"""Scaled two-feature shopping dataset: K-means, hierarchical and DBSCAN."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, dendrogram

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data"
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

def main():
    rng = np.random.default_rng(123)
    centers = np.array([[2.5, 30], [7.5, 75], [13.0, 45]])
    groups = [rng.normal(c, [1.0, 7.0], size=(30, 2)) for c in centers]
    X = np.vstack(groups)
    df = pd.DataFrame(X, columns=["Visits_per_month", "Monthly_spend"])
    df.to_csv(DATA / "shopping_three_features.csv", index=False)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    labels = {
        "K-means": KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_scaled),
        "Hierarchical": AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_scaled),
        "DBSCAN": DBSCAN(eps=0.55, min_samples=5).fit_predict(X_scaled)
    }
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, lab) in zip(axes, labels.items()):
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=lab, cmap="viridis", s=25)
        ax.set_title(name + " clusters")
        ax.set_xlabel("PCA 1"); ax.set_ylabel("PCA 2")
    fig.suptitle("Shopping data: cluster labels represented in PCA space")
    fig.tight_layout()
    fig.savefig(OUT / "shopping_clusters.png", dpi=160)
    plt.close(fig)

    Z = linkage(X_scaled, method="ward")
    fig, ax = plt.subplots(figsize=(10, 4))
    dendrogram(Z, truncate_mode="lastp", p=20, ax=ax)
    ax.set_title("Hierarchical clustering dendrogram (truncated)")
    ax.set_xlabel("Merged observations / cluster"); ax.set_ylabel("Ward distance")
    fig.tight_layout()
    fig.savefig(OUT / "hierarchical_dendrogram.png", dpi=160)
    plt.close(fig)

    report = [
        "Three-algorithm shopping clustering report",
        "Data: 90 synthetic observations, two features; seed=123.",
        "Preprocessing: StandardScaler fit on both features.",
        "Parameters: KMeans(k=3, n_init=10, random_state=42);",
        "AgglomerativeClustering(k=3, linkage='ward'); DBSCAN(eps=0.55, min_samples=5).",
        f"PCA explained variance ratio: {pca.explained_variance_ratio_.round(4).tolist()}",
        ""
    ]
    for name, lab in labels.items():
        counts = dict(zip(*np.unique(lab, return_counts=True)))
        report.append(f"{name} label counts: {counts}")
    report += [
        "",
        "Observation: K-means and Ward hierarchical clustering are configured to produce "
        "three groups, while DBSCAN determines dense regions from eps/min_samples and may "
        "label points as noise (-1). Scaling matters because visits and spending use "
        "different numeric ranges. PCA is used only to display the two-feature data; it "
        "does not establish that groups are real customer types.",
        "Limitation: synthetic data was generated with separated Gaussian clouds, so the "
        "visual structure is easier than many real-world datasets."
    ]
    output = "\n".join(report)
    print(output)
    (OUT / "clustering_report.txt").write_text(output, encoding="utf-8")

if __name__ == "__main__":
    main()
