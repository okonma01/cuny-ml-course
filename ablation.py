import json
from pathlib import Path

import pandas as pd
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from models import MODEL_SETTINGS, fit_model, tune_model
from study import NETWORK_GROUPS, load_simulations, ranking_metrics


def main():
    root = Path(__file__).resolve().parent
    output = root / "output"
    saved_splits = pd.read_csv(output / "splits.csv")
    results = []

    # Use one CPU thread for comparable fit times across classifiers.
    with threadpool_limits(limits=1):
        for seed, x, labels, splits, _, graph_seconds in load_simulations(root, saved_splits):
            train, validation = splits["train"], splits["validation"]
            train_x, val_x = x.iloc[train], x.iloc[validation]
            train_y, val_y = labels[train], labels[validation]

            if len(set(train_y)) != 2 or len(set(val_y)) != 2:
                raise ValueError(f"Seed {seed}: training and validation both need the two labels")

            for classifier, (parameter, _) in MODEL_SETTINGS.items():
                setting, tuning_seconds = tune_model(classifier, train_x, train_y, val_x, val_y)

                # Start with the full model so every removal has the same comparison.
                for removed, columns in {"none": [], **NETWORK_GROUPS}.items():
                    reduced_train = train_x.drop(columns=columns)
                    reduced_val = val_x.drop(columns=columns)
                    model, fit_seconds = fit_model(classifier, setting, reduced_train, train_y)
                    scores = model.predict_proba(reduced_val)[:, 1]
                    metrics = ranking_metrics(val_y, scores, reduced_val.index, budgets=(0.05,))

                    if removed == "none":
                        full = metrics

                    results.append({
                        "seed": seed, "classifier": classifier, "removed_group": removed,
                        "feature_count": reduced_train.shape[1], "parameter": parameter,
                        "setting": json.dumps(setting), "sklearn_version": sklearn_version,
                        "graph_seconds": graph_seconds, "tuning_fit_seconds": tuning_seconds,
                        "fit_seconds": fit_seconds, **metrics,
                        "delta_recall_5": metrics["recall_5"] - full["recall_5"],
                        "delta_average_precision": metrics["average_precision"] - full["average_precision"],
                    })

                print(f"Seed {seed}: finished {classifier} with {parameter}={setting}", flush=True)

    pd.DataFrame(results).to_csv(output / "ablation_results.csv", index=False, float_format="%.8f")
    print(f"Saved {len(results)} rows to output/ablation_results.csv")


if __name__ == "__main__":
    main()
