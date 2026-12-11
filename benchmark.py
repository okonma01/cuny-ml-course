import json
from pathlib import Path

import pandas as pd
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from models import MODEL_SETTINGS, fit_model, tune_model
from study import BASIC, NETWORK, load_simulations, ranking_metrics

BUDGETS = (1, 5, 10)


def main():
    root = Path(__file__).resolve().parent
    output = root / "output"
    saved_splits = pd.read_csv(output / "splits.csv")
    results = []
    predictions = []

    with threadpool_limits(limits=1):
        for seed, x, labels, splits, _, graph_seconds in load_simulations(root, saved_splits):
            train, validation, test = splits["train"], splits["validation"], splits["test"]
            train_y, val_y, test_y = labels[train], labels[validation], labels[test]
            scores_by_account = pd.DataFrame({
                "seed": seed, "account_id": x.index[test], "is_suspicious": test_y,
            })

            if any(len(set(y)) != 2 for y in (train_y, val_y, test_y)):
                raise ValueError(f"Seed {seed}: each split needs both labels")

            for classifier, (parameter, _) in MODEL_SETTINGS.items():
                for feature_set, columns in (("basic", BASIC), ("combined", BASIC + NETWORK)):
                    features = x[columns]
                    train_x, val_x, test_x = features.iloc[train], features.iloc[validation], features.iloc[test]
                    setting, tuning_seconds = tune_model(classifier, train_x, train_y, val_x, val_y)
                    model, fit_seconds = fit_model(classifier, setting, train_x, train_y)
                    scores = model.predict_proba(test_x)[:, 1]
                    scores_by_account[f"{classifier}_{feature_set}"] = scores
                    metrics = ranking_metrics(test_y, scores, test_x.index, budgets=tuple(b / 100 for b in BUDGETS))

                    if feature_set == "basic":
                        baseline = metrics

                    results.append({
                        "seed": seed, "classifier": classifier, "feature_set": feature_set,
                        "feature_count": len(columns), "parameter": parameter, "setting": json.dumps(setting),
                        "sklearn_version": sklearn_version, "graph_seconds": graph_seconds,
                        "tuning_fit_seconds": tuning_seconds, "fit_seconds": fit_seconds, **metrics,
                        **{f"random_recall_{b}": metrics[f"k_{b}"] / len(test_y) for b in BUDGETS},
                        **{f"delta_recall_{b}": metrics[f"recall_{b}"] - baseline[f"recall_{b}"] for b in BUDGETS},
                    })

                print(f"Seed {seed}: tested both feature sets with {classifier}", flush=True)

            predictions.append(scores_by_account)

    pd.DataFrame(results).to_csv(output / "benchmark_results.csv", index=False)
    scores = pd.concat(predictions, ignore_index=True)
    scores.to_csv(output / "risk_predictions.csv", index=False)
    print(f"Saved {len(results)} benchmark rows and scores for {len(scores):,} test accounts")


if __name__ == "__main__":
    main()
