"""Compare one Decision Tree with a Random Forest on the Iris dataset."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target
    )
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42)
    }
    lines = ["Tree vs Forest on Iris", "Dataset: sklearn Iris; seed=42; test_size=0.25",
             "Decision tree max_depth=3; random forest n_estimators=150", ""]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = accuracy_score(y_test, pred)
        lines += [f"{name} accuracy: {score:.4f}", classification_report(
            y_test, pred, target_names=iris.target_names, zero_division=0)]
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=iris.target_names, ax=ax, colorbar=False
        )
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(OUT / "iris_tree_vs_forest.png", dpi=160)
    plt.close(fig)
    report = "\n".join(lines)
    print(report)
    (OUT / "iris_tree_vs_forest_report.txt").write_text(report, encoding="utf-8")

if __name__ == "__main__":
    main()
