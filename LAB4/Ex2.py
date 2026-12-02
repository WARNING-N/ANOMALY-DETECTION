
import numpy as np

from scipy.io import loadmat

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score


data = loadmat('cardio.mat')

X = data['X']
y = data['y'].flatten().astype(int)


y = 1 - 2 * y


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.6,
    random_state=42,
    stratify=y
)


contamination_train = np.mean(y_train == -1)

print("Training contamination:", contamination_train)


nu_values = sorted(set([
    0.01,
    0.05,
    contamination_train,
    0.15,
    0.25
]))


param_grid = [
    {
        'oneclasssvm__kernel': ['linear'],
        'oneclasssvm__nu': nu_values
    },
    {
        'oneclasssvm__kernel': ['rbf', 'poly'],
        'oneclasssvm__gamma': [
            'scale',
            'auto',
            0.001,
            0.01,
            0.1,
            1
        ],
        'oneclasssvm__nu': nu_values
    }
]


pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('oneclasssvm', OneClassSVM())
])


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring='balanced_accuracy',
    cv=cv,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)


print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest Cross-Validation Balanced Accuracy:")
print(grid_search.best_score_)


best_model = grid_search.best_estimator_

y_pred_test = best_model.predict(X_test)


y_pred_test_pyod = (1 - y_pred_test) // 2

y_test_pyod = (1 - y_test) // 2


balanced_acc = balanced_accuracy_score(
    y_test_pyod,
    y_pred_test_pyod
)

print("\nBalanced Accuracy on Test Set:", balanced_acc)
