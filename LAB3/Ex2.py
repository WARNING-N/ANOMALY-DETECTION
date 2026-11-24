
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs

from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA


def run_experiment(dim, centers, n_bins=100,
                   hidden_neurons=[50, 100]):

    X_train, _ = make_blobs(
        n_samples=1000,
        centers=centers,
        cluster_std=1.0,
        n_features=dim,
        random_state=42
    )

    model_IF = IForest(
        contamination=0.02,
        n_estimators=100,
        random_state=42
    )
    model_IF.fit(X_train)

    model_DIF = DIF(
        hidden_neurons=hidden_neurons,
        n_ensemble=10,
        n_estimators=6,
        contamination=0.02,
        random_state=42
    )
    model_DIF.fit(X_train)

    model_LODA = LODA(
        n_bins=n_bins,
        n_random_cuts=100,
        contamination=0.02,
        random_state=42
    )
    model_LODA.fit(X_train)

    test_samples = np.random.uniform(
        -10, 20,
        size=(1000, dim)
    )

    scores_IF = model_IF.decision_function(test_samples)
    scores_DIF = model_DIF.decision_function(test_samples)
    scores_LODA = model_LODA.decision_function(test_samples)

    fig = plt.figure(figsize=(18, 6))

    scores = [
        (scores_IF, "Isolation Forest"),
        (scores_DIF, "Deep Isolation Forest"),
        (scores_LODA, "LODA")
    ]

    for i, (anomaly_scores, title) in enumerate(scores):

        if dim == 2:
            ax = fig.add_subplot(1, 3, i + 1)

            scatter = ax.scatter(
                test_samples[:, 0],
                test_samples[:, 1],
                c=anomaly_scores,
                cmap="viridis",
                s=20
            )

            ax.set_xlabel("Feature 1")
            ax.set_ylabel("Feature 2")

        else:
            ax = fig.add_subplot(1, 3, i + 1, projection="3d")

            scatter = ax.scatter(
                test_samples[:, 0],
                test_samples[:, 1],
                test_samples[:, 2],
                c=anomaly_scores,
                cmap="viridis",
                s=20
            )

            ax.set_xlabel("Feature 1")
            ax.set_ylabel("Feature 2")
            ax.set_zlabel("Feature 3")

        ax.set_title(title)

        fig.colorbar(
            scatter,
            ax=ax,
            label="Anomaly Score",
            shrink=0.7
        )

    plt.suptitle(f"Anomaly Detection - {dim}D")
    plt.tight_layout()
    plt.show()

    return model_IF, model_DIF, model_LODA


models_2d = run_experiment(
    dim=2,
    centers=[(10, 0), (0, 10)],
    n_bins=100
)

models_3d = run_experiment(
    dim=3,
    centers=[(0, 10, 0), (10, 0, 10)],
    n_bins=100
)
