
from scipy.io import loadmat

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA

import numpy as np


data = loadmat('shuttle.mat')

X = data['X']
y = data['y'].ravel()

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Original labels:", np.unique(y, return_counts=True))


classes, counts = np.unique(y, return_counts=True)

if len(classes) != 2:
    raise ValueError("The dataset must contain exactly two classes.")

anomaly_class = classes[np.argmin(counts)]

y_binary = (y == anomaly_class).astype(int)

print("Binary labels:", np.unique(y_binary, return_counts=True))


ba_if, roc_auc_if = [], []
ba_dif, roc_auc_dif = [], []
ba_loda, roc_auc_loda = [], []


n_splits = 10

for seed in range(n_splits):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_binary,
        test_size=0.4,
        random_state=seed,
        stratify=y_binary
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    contamination = np.mean(y_train == 1)

    model_if = IForest(
        contamination=contamination,
        n_estimators=100,
        random_state=seed
    )

    model_dif = DIF(
        hidden_neurons=[32, 16],
        n_ensemble=5,
        n_estimators=6,
        contamination=contamination,
        random_state=seed
    )

    model_loda = LODA(
        n_bins=10,
        n_random_cuts=100,
        contamination=contamination,
        random_state=seed
    )

    model_if.fit(X_train)

    pred_if = model_if.predict(X_test)
    scores_if = model_if.decision_function(X_test)

    ba_if.append(
        balanced_accuracy_score(y_test, pred_if)
    )

    roc_auc_if.append(
        roc_auc_score(y_test, scores_if)
    )


    model_dif.fit(X_train)

    pred_dif = model_dif.predict(X_test)
    scores_dif = model_dif.decision_function(X_test)

    ba_dif.append(
        balanced_accuracy_score(y_test, pred_dif)
    )

    roc_auc_dif.append(
        roc_auc_score(y_test, scores_dif)
    )


    model_loda.fit(X_train)

    pred_loda = model_loda.predict(X_test)
    scores_loda = model_loda.decision_function(X_test)

    ba_loda.append(
        balanced_accuracy_score(y_test, pred_loda)
    )

    roc_auc_loda.append(
        roc_auc_score(y_test, scores_loda)
    )



results = {
    "IForest": {
        "BA": (np.mean(ba_if), np.std(ba_if)),
        "ROC AUC": (np.mean(roc_auc_if), np.std(roc_auc_if))
    },

    "DIF": {
        "BA": (np.mean(ba_dif), np.std(ba_dif)),
        "ROC AUC": (np.mean(roc_auc_dif), np.std(roc_auc_dif))
    },

    "LODA": {
        "BA": (np.mean(ba_loda), np.std(ba_loda)),
        "ROC AUC": (np.mean(roc_auc_loda), np.std(roc_auc_loda))
    }
}



for model_name, metrics in results.items():

    print(f"\n{model_name} Results:")

    for metric_name, (mean, std) in metrics.items():

        print(
            f"{metric_name}: "
            f"{mean:.3f} +/- {std:.3f}"
        )
