
import numpy as np

from scipy.io import loadmat

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD


data = loadmat('shuttle.mat')

X = data['X']
y = data['y'].flatten().astype(int)


y = y.astype(int)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.5,
    random_state=42,
    stratify=y
)


scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


contamination_train = np.mean(y_train)

print("Training contamination:", contamination_train)


model_ocsvm = OCSVM(
    kernel='rbf',
    nu=contamination_train,
    contamination=contamination_train
)

model_ocsvm.fit(X_train)

y_pred_ocsvm = model_ocsvm.predict(X_test)

y_scores_ocsvm = model_ocsvm.decision_function(X_test)


ba_ocsvm = balanced_accuracy_score(
    y_test,
    y_pred_ocsvm
)

roc_ocsvm = roc_auc_score(
    y_test,
    y_scores_ocsvm
)

print("\nOC-SVM")
print("Balanced Accuracy:", ba_ocsvm)
print("ROC AUC:", roc_ocsvm)



def train_deep_svdd(hidden_neurons):

    model = DeepSVDD(
        n_features=X_train.shape[1],
        hidden_neurons=hidden_neurons,
        epochs=50,
        batch_size=256,
        contamination=contamination_train,
        preprocessing=False,
        random_state=42,
        verbose=0
    )

    model.fit(X_train)

    y_pred = model.predict(X_test)

    y_scores = model.decision_function(X_test)

    ba = balanced_accuracy_score(
        y_test,
        y_pred
    )

    roc = roc_auc_score(
        y_test,
        y_scores
    )

    print("\nDeepSVDD Architecture:", hidden_neurons)
    print("Balanced Accuracy:", ba)
    print("ROC AUC:", roc)

    return ba, roc



architectures = [
    [64, 32],
    [128, 64],
    [128, 64, 32]
]

results = []

for architecture in architectures:

    ba, roc = train_deep_svdd(architecture)

    results.append((architecture, ba, roc))


print("\nDeepSVDD Architecture Comparison")

for architecture, ba, roc in results:

    print(
        "Architecture:", architecture,
        "| Balanced Accuracy:", ba,
        "| ROC AUC:", roc
    )
