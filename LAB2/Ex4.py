
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import loadmat

from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score

from pyod.models.knn import KNN
from pyod.models.combination import average, maximization
from pyod.utils.utility import standardizer


data = loadmat("cardio.mat")

print("Variables in MAT file:", data.keys())

X = data["X"]
y = data["y"].ravel()

print("Dataset shape:", X.shape)
print("Labels shape:", y.shape)

print("Number of anomalies:", np.sum(y == 1))
print("Number of normal points:", np.sum(y == 0))


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

print("\nTrain:", X_train.shape)
print("Test:", X_test.shape)


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


k_values = np.arange(30, 121, 10)

n_models = len(k_values)

train_scores = np.zeros(
    (X_train.shape[0], n_models)
)

test_scores = np.zeros(
    (X_test.shape[0], n_models)
)

print("\nIndividual KNN results:")

for i, k in enumerate(k_values):

    clf = KNN(
        contamination=0.096,
        n_neighbors=int(k)
    )

    clf.fit(X_train)

    train_scores[:, i] = clf.decision_scores_

    test_scores[:, i] = clf.decision_function(X_test)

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


train_scores_norm, test_scores_norm = standardizer(
    train_scores,
    test_scores
)


average_train = average(train_scores_norm)
average_test = average(test_scores_norm)

threshold_avg = np.quantile(
    average_train,
    1 - 0.096
)

average_train_pred = (
    average_train > threshold_avg
).astype(int)

average_test_pred = (
    average_test > threshold_avg
).astype(int)


max_train = maximization(train_scores_norm)
max_test = maximization(test_scores_norm)

threshold_max = np.quantile(
    max_train,
    1 - 0.096
)

max_train_pred = (
    max_train > threshold_max
).astype(int)

max_test_pred = (
    max_test > threshold_max
).astype(int)



print("\n AVERAGE ")

print(
    "Train BA:",
    balanced_accuracy_score(y_train, average_train_pred)
)

print(
    "Test BA:",
    balanced_accuracy_score(y_test, average_test_pred)
)


print("\nMAXIMIZATION ")

print(
    "Train BA:",
    balanced_accuracy_score(y_train, max_train_pred)
)

print(
    "Test BA:",
    balanced_accuracy_score(y_test, max_test_pred)
)
