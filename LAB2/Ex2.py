
import numpy as np
import matplotlib.pyplot as plt

from pyod.utils.data import generate_data_clusters
from pyod.models.knn import KNN
from sklearn.metrics import balanced_accuracy_score

X_train, X_test, y_train, y_test = generate_data_clusters(
    n_train=400,
    n_test=200,
    n_features=2,
    n_clusters=2,
    contamination=0.1,
    random_state=42
)

print("Train:", X_train.shape)
print("Test:", X_test.shape)

k_values = [3, 5, 10, 30, 50]

fig, axes = plt.subplots(
    len(k_values), 4,
    figsize=(20, 5 * len(k_values))
)

for i, k in enumerate(k_values):

    clf = KNN(
        contamination=0.1,
        n_neighbors=k
    )

    clf.fit(X_train)

    train_pred = clf.labels_
    test_pred = clf.predict(X_test)

    train_ba = balanced_accuracy_score(
        y_train, train_pred
    )

    test_ba = balanced_accuracy_score(
        y_test, test_pred
    )

    print(f"\nK = {k}")
    print(f"Train BA = {train_ba:.4f}")
    print(f"Test BA  = {test_ba:.4f}")

    datasets = [
        (X_train, y_train, "Train - Ground Truth"),
        (X_train, train_pred, "Train - Predicted"),
        (X_test, y_test, "Test - Ground Truth"),
        (X_test, test_pred, "Test - Predicted")
    ]

    for j, (X, labels, title) in enumerate(datasets):

        ax = axes[i, j]

        ax.scatter(
            X[:, 0],
            X[:, 1],
            c=labels,
            cmap="coolwarm",
            s=25
        )

        ax.set_title(f"K={k}: {title}")
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.grid()

plt.tight_layout()
plt.show()
