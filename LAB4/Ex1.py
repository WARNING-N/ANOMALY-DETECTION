
import numpy as np
import matplotlib.pyplot as plt

from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD

from sklearn.metrics import balanced_accuracy_score, roc_auc_score


X_train, X_test, y_train, y_test = generate_data(
    n_train=300,
    n_test=200,
    n_features=3,
    contamination=0.15,
    random_state=42
)


def plot_results(X_train, y_train, X_test, y_test,
                 y_pred_train, y_pred_test, model_name):

    fig = plt.figure(figsize=(15, 12))

    plots = [
        (X_train, y_train, "Train - Ground Truth"),
        (X_train, y_pred_train, "Train - Predictions"),
        (X_test, y_test, "Test - Ground Truth"),
        (X_test, y_pred_test, "Test - Predictions")
    ]

    for i, (X, labels, title) in enumerate(plots):

        ax = fig.add_subplot(2, 2, i + 1, projection='3d')

        normal = X[labels == 0]
        anomalies = X[labels == 1]

        ax.scatter(
            normal[:, 0], normal[:, 1], normal[:, 2],
            color='blue', label='Normal data'
        )

        ax.scatter(
            anomalies[:, 0], anomalies[:, 1], anomalies[:, 2],
            color='red', label='Anomalies'
        )

        ax.set_title(title)
        ax.set_xlabel('X axis')
        ax.set_ylabel('Y axis')
        ax.set_zlabel('Z axis')
        ax.legend()

    fig.suptitle(model_name, fontsize=16)
    plt.tight_layout()
    plt.show()


model_linear = OCSVM(
    kernel='linear',
    nu=0.15,
    contamination=0.15
)

model_linear.fit(X_train)

y_pred_train_linear = model_linear.predict(X_train)
y_pred_test_linear = model_linear.predict(X_test)

y_scores_linear = model_linear.decision_function(X_test)

ba_linear = balanced_accuracy_score(y_test, y_pred_test_linear)
roc_linear = roc_auc_score(y_test, y_scores_linear)

print("OC-SVM Linear Kernel")
print("Balanced Accuracy:", ba_linear)
print("ROC AUC:", roc_linear)


plot_results(
    X_train, y_train,
    X_test, y_test,
    y_pred_train_linear,
    y_pred_test_linear,
    "OC-SVM - Linear Kernel"
)


model_rbf = OCSVM(
    kernel='rbf',
    nu=0.15,
    contamination=0.15
)

model_rbf.fit(X_train)

y_pred_train_rbf = model_rbf.predict(X_train)
y_pred_test_rbf = model_rbf.predict(X_test)

y_scores_rbf = model_rbf.decision_function(X_test)

ba_rbf = balanced_accuracy_score(y_test, y_pred_test_rbf)
roc_rbf = roc_auc_score(y_test, y_scores_rbf)

print("\nOC-SVM RBF Kernel")
print("Balanced Accuracy:", ba_rbf)
print("ROC AUC:", roc_rbf)


plot_results(
    X_train, y_train,
    X_test, y_test,
    y_pred_train_rbf,
    y_pred_test_rbf,
    "OC-SVM - RBF Kernel"
)


model_deep = DeepSVDD(
    n_features=3,
    hidden_neurons=[16, 8],
    epochs=100,
    batch_size=32,
    contamination=0.15,
    random_state=42,
    verbose=0
)

model_deep.fit(X_train)

y_pred_train_deep = model_deep.predict(X_train)
y_pred_test_deep = model_deep.predict(X_test)

y_scores_deep = model_deep.decision_function(X_test)

ba_deep = balanced_accuracy_score(y_test, y_pred_test_deep)
roc_deep = roc_auc_score(y_test, y_scores_deep)

print("\nDeepSVDD")
print("Balanced Accuracy:", ba_deep)
print("ROC AUC:", roc_deep)


plot_results(
    X_train, y_train,
    X_test, y_test,
    y_pred_train_deep,
    y_pred_test_deep,
    "DeepSVDD"
)
