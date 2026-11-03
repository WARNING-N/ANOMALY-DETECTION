import numpy as np
import matplotlib.pyplot as plt
# 2D Linear Model

np.random.seed(42)

a = 2
b = -1
c = 3
n = 100

def calculate_leverage(X):
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    return np.diag(H)


def generate_2d_data(noise_std):

    x1 = np.random.normal(0, 1, (n, 2))

    x2 = np.random.normal(0, 5, (n, 2))

    x3 = np.random.normal(0, 1, (n, 2))
    
    x4 = np.random.normal(0, 5, (n, 2))

    datasets = []

    for i, points in enumerate([x1, x2, x3, x4]):

        noise = noise_std

        if i == 2 or i == 3:
            noise *= 5

        y = a * points[:, 0] + b * points[:, 1] + c
        y += np.random.normal(0, noise, n)

        datasets.append((points, y))

    return datasets


fig, axes = plt.subplots(3, 4, figsize=(18, 12))

for row, noise in enumerate([0.1, 1, 3]):

    datasets = generate_2d_data(noise)

    for col, (points, y) in enumerate(datasets):

        X = np.column_stack((
            np.ones(n),
            points[:, 0],
            points[:, 1]
        ))

        leverage = calculate_leverage(X)

        top_indices = np.argsort(leverage)[-5:]

        ax = axes[row, col]

        scatter = ax.scatter(
            points[:, 0],
            points[:, 1],
            c=y,
            cmap="viridis"
        )

        ax.scatter(
            points[top_indices, 0],
            points[top_indices, 1],
            color="red",
            marker="x",
            s=100
        )

        ax.set_title(
            f"Noise={noise}, Type={col + 1}"
        )

        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.grid()

plt.tight_layout()
plt.show()
