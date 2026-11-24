
from sklearn.datasets import make_blobs
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

X, _ = make_blobs(
    n_samples=500,
    centers=[(0, 0)],
    cluster_std=1.0,
    n_features=2,
    random_state=42
)

plt.scatter(X[:, 0], X[:, 1])
plt.title("Training Data")
plt.xlabel("X1")
plt.ylabel("X2")
plt.show()

n_projections = 5
projections = []

for _ in range(n_projections):
    vec = np.random.multivariate_normal(
        mean=[0, 0],
        cov=np.eye(2)
    )

    unit_vec = vec / np.linalg.norm(vec)
    projections.append(unit_vec)

n_bins = 30
histograms = []

for proj in projections:
    projected_data = X @ proj

    low = projected_data.min() - 1
    high = projected_data.max() + 1

    counts, bin_edges = np.histogram(
        projected_data,
        bins=n_bins,
        range=(low, high)
    )

    probabilities = counts / counts.sum()

    histograms.append((probabilities, bin_edges))


def compute_anomaly_score(sample, histograms, projections):
    scores = []

    for (probabilities, bin_edges), proj in zip(
        histograms, projections
    ):
        projected_value = sample @ proj

        bin_index = np.searchsorted(
            bin_edges,
            projected_value,
            side='right'
        ) - 1

        if projected_value == bin_edges[-1]:
            bin_index = len(probabilities) - 1

        if 0 <= bin_index < len(probabilities):
            prob = probabilities[bin_index]
        else:
            prob = 0

        scores.append(prob)

    return np.mean(scores)


test_samples = np.random.uniform(
    -3, 3,
    size=(500, 2)
)

test_scores = np.array([
    compute_anomaly_score(sample, histograms, projections)
    for sample in test_samples
])

plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    test_samples[:, 0],
    test_samples[:, 1],
    c=test_scores,
    cmap='viridis',
    s=20
)

plt.colorbar(scatter, label='Mean probability')
plt.title('LODA - Test Data Anomaly Scores')
plt.xlabel('X1')
plt.ylabel('X2')
plt.show()

for n_bins in [10, 30, 50, 100]:
    histograms = []

    for proj in projections:
        projected_data = X @ proj

        low = projected_data.min() - 1
        high = projected_data.max() + 1

        counts, bin_edges = np.histogram(
            projected_data,
            bins=n_bins,
            range=(low, high)
        )

        probabilities = counts / counts.sum()
        histograms.append((probabilities, bin_edges))

    test_scores = np.array([
        compute_anomaly_score(sample, histograms, projections)
        for sample in test_samples
    ])

    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(
        test_samples[:, 0],
        test_samples[:, 1],
        c=test_scores,
        cmap='viridis',
        s=20
    )

    plt.colorbar(scatter, label='Mean probability')
    plt.title(f'LODA - {n_bins} bins')
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.show()
