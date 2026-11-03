
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from pyod.models.knn import KNN
from pyod.models.lof import LOF

np.random.seed(11)

X, y = make_blobs(
    n_samples=[200, 100],
    centers=[(-10, -10), (10, 10)],
    cluster_std=[2, 6],
    n_features=2,
    random_state=42
)

k_values = [5, 10, 20, 30]

for k in k_values:

    knn = KNN(
        contamination=0.07,
        n_neighbors=k
    )

    knn.fit(X)

    knn_labels = knn.labels_

    lof = LOF(
        contamination=0.07,
        n_neighbors=k
    )

    lof.fit(X)

    lof_labels = lof.labels_

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].scatter(
        X[:, 0],
        X[:, 1],
        c=knn_labels,
        cmap="coolwarm",
        s=30
    )

    axes[0].set_title(f"KNN - K={k}")

    axes[1].scatter(
        X[:, 0],
        X[:, 1],
        c=lof_labels,
        cmap="coolwarm",
        s=30
    )

    axes[1].set_title(f"LOF - K={k}")

    for ax in axes:
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid()

    plt.tight_layout()
    plt.show()

    print(f"\nK = {k}")
    print("KNN anomalies:", np.sum(knn_labels == 1))
    print("LOF anomalies:", np.sum(lof_labels == 1))
