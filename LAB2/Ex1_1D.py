
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

a = 2
b = 3
n = 100

def calculate_leverage(X):
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    return np.diag(H)

def generate_data(noise_std):

    x1 = np.random.normal(0, 1, n)
    y1 = a * x1 + b + np.random.normal(0, noise_std, n)

    x2 = np.random.normal(0, 5, n)
    y2 = a * x2 + b + np.random.normal(0, noise_std, n)

    x3 = np.random.normal(0, 1, n)
    y3 = a * x3 + b + np.random.normal(0, noise_std * 5, n)

    x4 = np.random.normal(0, 5, n)
    y4 = a * x4 + b + np.random.normal(0, noise_std * 5, n)

    return [(x1, y1), (x2, y2),
            (x3, y3), (x4, y4)]

noise_values = [0.1, 1, 3]

fig, axes = plt.subplots(3, 4, figsize=(18, 12))

titles = [
    "Normal",
    "High variance X",
    "High variance Y",
    "High variance X and Y"
]

for row, noise in enumerate(noise_values):

    datasets = generate_data(noise)

    for col, (x, y) in enumerate(datasets):

        X = np.column_stack((np.ones(n), x))

        leverage = calculate_leverage(X)

        top_indices = np.argsort(leverage)[-5:]

        ax = axes[row, col]

        ax.scatter(x, y, alpha=0.5, label="Points")

        ax.scatter(
            x[top_indices],
            y[top_indices],
            color="red",
            s=60,
            label="Highest leverage"
        )

        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, a * x_line + b, color="green")

        if row == 0:
            ax.set_title(titles[col])

        if col == 0:
            ax.set_ylabel(f"Noise std = {noise}")

        ax.legend(fontsize=7)
        ax.grid()

plt.tight_layout()
plt.show()
