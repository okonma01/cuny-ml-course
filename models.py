import warnings
from time import perf_counter

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from study import ranking_metrics

# Simpler settings come first and win when both validation metrics tie.
MODEL_SETTINGS = {
    "logistic_regression": ("C", (0.1, 1, 10)),
    "random_forest": ("max_depth", (4, 8, None)),
    "hist_gradient_boosting": ("max_leaf_nodes", (7, 15, 31)),
}


def fit_model(classifier, setting, train_x, train_y):
    if classifier == "logistic_regression":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=setting, solver="lbfgs", max_iter=2000, class_weight="balanced"),
        )
    elif classifier == "random_forest":
        model = RandomForestClassifier(
            max_depth=setting, n_estimators=200, min_samples_leaf=5, max_features=None,
            class_weight="balanced", random_state=24850015, n_jobs=1,
        )
    elif classifier == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=setting, max_iter=100, learning_rate=0.1, min_samples_leaf=20,
            class_weight="balanced", early_stopping=False, random_state=24850015,
        )
    else:
        raise ValueError(f"Unknown classifier {classifier}")

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        started = perf_counter()
        model.fit(train_x, train_y)
        fit_seconds = perf_counter() - started

    return model, fit_seconds


def tune_model(classifier, train_x, train_y, val_x, val_y):
    best_score = (-1, -1)
    best_setting = None
    tuning_seconds = 0

    for setting in MODEL_SETTINGS[classifier][1]:
        model, fit_seconds = fit_model(classifier, setting, train_x, train_y)
        tuning_seconds += fit_seconds
        scores = model.predict_proba(val_x)[:, 1]
        metrics = ranking_metrics(val_y, scores, val_x.index, budgets=(0.05,))
        score = (metrics["recall_5"], metrics["average_precision"])

        if score > best_score:
            best_score = score
            best_setting = setting

    return best_setting, tuning_seconds
