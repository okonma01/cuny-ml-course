import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

TRANSFER_COLUMNS = ["step", "nameOrig", "nameDest", "amount"]
BASIC = [f"{side}_{field}" for side in ("in", "out")
         for field in ("count", "amount", "mean", "max", "std", "active_steps", "span")]
BASIC += ["net_flow", "inactive"]
NETWORK_GROUPS = {
    "distinct_partners": ["in_partners", "out_partners", "total_partners"],
    "repeated_reciprocal": ["in_repeat_ratio", "out_repeat_ratio", "reciprocal_fraction"],
    "partner_concentration": ["in_hhi", "in_max_share", "out_hhi", "out_max_share"],
    "local_connections": ["clustering", "mean_neighbor_degree"],
}
NETWORK = [column for group in NETWORK_GROUPS.values() for column in group]


def strict_labels(values):
    text = pd.Series(values).astype(str).str.lower()

    if not text.isin(["true", "false"]).all():
        raise ValueError("Account labels must explicitly be true or false")

    return text.eq("true").to_numpy(dtype=int)


def validate_data(accounts, transfers, total_steps):
    if not set(TRANSFER_COLUMNS).issubset(transfers.columns):
        raise ValueError("Missing raw transaction columns")

    if accounts["ACCOUNT_ID"].isna().any() or accounts["ACCOUNT_ID"].duplicated().any():
        raise ValueError("Account keys must be present and unique")

    strict_labels(accounts["IS_SAR"])

    ids = set(accounts.ACCOUNT_ID)

    if not set(transfers.nameOrig).union(transfers.nameDest).issubset(ids):
        raise ValueError("Transfer endpoint missing from account table")

    if not np.isfinite(transfers[["amount", "step"]].to_numpy()).all():
        raise ValueError("Amounts and steps must be finite")

    if (transfers.amount < 0).any() or not transfers.step.between(0, total_steps - 1).all():
        raise ValueError("Negative amount or step outside configured simulation")

    if not (transfers.step == np.floor(transfers.step)).all():
        raise ValueError("Simulation steps must be integers")


def divide_or_zero(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros(len(denominator)), where=denominator != 0)


def features(account_ids, transfers, *, runtime=None):
    index = pd.Index(account_ids, name="account_id")
    tx = transfers[TRANSFER_COLUMNS]
    x = pd.DataFrame(index=index)

    if not tx.nameOrig.isin(index).all() or not tx.nameDest.isin(index).all():
        raise ValueError("Unknown feature endpoint")

    for direction, endpoint in (("in", "nameDest"), ("out", "nameOrig")):
        grouped = tx.groupby(endpoint)
        values = grouped.amount.agg(count="size", amount="sum", mean="mean", max="max")

        for field in values.columns:
            x[f"{direction}_{field}"] = values[field].reindex(index).fillna(0)

        x[f"{direction}_std"] = grouped.amount.std(ddof=0).reindex(index).fillna(0)
        x[f"{direction}_active_steps"] = grouped.step.nunique().reindex(index, fill_value=0)
        span = grouped.step.max() - grouped.step.min() + 1
        x[f"{direction}_span"] = span.reindex(index, fill_value=0)

    x["net_flow"] = x.in_amount - x.out_amount
    x["inactive"] = (x.in_count + x.out_count == 0).astype(int)

    graph_start = perf_counter()
    # Self-transfers count toward transaction totals but not graph features.
    edges = tx.loc[tx.nameOrig != tx.nameDest]
    pairs = edges.groupby(["nameOrig", "nameDest"]).amount.agg(count="size", amount="sum").reset_index()
    src = index.get_indexer(pairs.nameOrig)
    dst = index.get_indexer(pairs.nameDest)
    adjacency = sparse.coo_matrix(
        (np.ones(len(pairs)), (src, dst)), shape=(len(index), len(index)),
    ).tocsr()
    undirected = adjacency.maximum(adjacency.T)
    degree = undirected.sum(axis=1).A1
    reciprocal = adjacency.multiply(adjacency.T).sum(axis=1).A1
    x["in_partners"] = adjacency.sum(axis=0).A1
    x["out_partners"] = adjacency.sum(axis=1).A1
    x["total_partners"] = degree
    x["reciprocal_fraction"] = divide_or_zero(reciprocal, degree)

    for direction, endpoint in (("in", "nameDest"), ("out", "nameOrig")):
        grouped = pairs.groupby(endpoint)
        counts = grouped["count"].sum().reindex(index, fill_value=0).to_numpy()
        x[f"{direction}_repeat_ratio"] = divide_or_zero(counts, x[f"{direction}_partners"].to_numpy())
        totals = grouped.amount.transform("sum").to_numpy()
        shares = pd.Series(divide_or_zero(pairs.amount.to_numpy(), totals), index=pairs.index)
        x[f"{direction}_hhi"] = shares.pow(2).groupby(pairs[endpoint]).sum().reindex(index, fill_value=0)
        x[f"{direction}_max_share"] = shares.groupby(pairs[endpoint]).max().reindex(index, fill_value=0)

    # Each link between two neighbors is counted in both directions.
    neighbor_links_twice = (undirected @ undirected).multiply(undirected).sum(axis=1).A1
    x["clustering"] = divide_or_zero(neighbor_links_twice, degree * (degree - 1))
    x["mean_neighbor_degree"] = divide_or_zero(undirected @ degree, degree)

    if runtime is not None:
        runtime["graph_seconds"] = perf_counter() - graph_start

    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Non-finite features")

    return x[BASIC + NETWORK]


def split_accounts(labels, seed):
    train, holdout = train_test_split(np.arange(len(labels)), test_size=0.4,
                                     stratify=labels, random_state=seed)
    val, test = train_test_split(holdout, test_size=0.5, stratify=labels[holdout], random_state=seed)

    for group in (train, val, test):
        if len(np.unique(labels[group])) != 2:
            raise ValueError("Each split must include positive and negative accounts")

    return {"train": train, "validation": val, "test": test}


def ranking_metrics(labels, scores, account_ids, budgets=(0.01, 0.05, 0.10)):
    labels, scores = np.asarray(labels), np.asarray(scores)

    if len(labels) == 0 or not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid ranking input")

    order = np.lexsort((np.asarray(account_ids), -scores))
    positive = int(labels.sum())
    result = {"average_precision": float(average_precision_score(labels, scores)) if positive else None,
              "positive_count": positive, "negative_count": int(len(labels) - positive),
              "prevalence": float(labels.mean())}

    for budget in budgets:
        k = max(1, math.ceil(budget * len(labels)))
        hits = int(labels[order[:k]].sum())
        key = str(round(100 * budget))
        result.update({f"k_{key}": k, f"hits_{key}": hits, f"false_alarms_{key}": k - hits,
                       f"recall_{key}": hits / positive if positive else None,
                       f"precision_{key}": hits / k})

    return result


def load_simulations(root, saved_splits=None):
    config = json.loads((root / "configs/amlsim.json").read_text())
    total_steps = config["general"]["total_steps"]
    seeds = (101, 202, 303)

    if saved_splits is not None and set(saved_splits.seed) != set(seeds):
        raise ValueError("Saved splits must cover the three planned seeds")

    for seed in seeds:
        run = f"seed_{seed}_{total_steps}"
        generated = root / "data/generated" / run
        accounts = pd.read_csv(generated / "accounts.csv").sort_values("ACCOUNT_ID")
        alerts = pd.read_csv(generated / "alert_members.csv")
        transfers = pd.read_csv(root / "data/raw" / run / "tx_log.csv")
        validate_data(accounts, transfers, total_steps)
        ids = accounts["ACCOUNT_ID"].to_numpy()
        labels = strict_labels(accounts["IS_SAR"])
        flagged = set(ids[labels == 1])
        alert_labels = strict_labels(alerts["isSAR"])

        if flagged != set(alerts.loc[alert_labels == 1, "accountID"]):
            raise ValueError(f"Seed {seed}: account labels do not match the alert file")

        if saved_splits is None:
            splits = split_accounts(labels, 2480015)
        else:
            saved = saved_splits.loc[saved_splits.seed == seed]

            if not np.array_equal(saved.account_id, ids) or set(saved.split) != {"train", "validation", "test"}:
                raise ValueError(f"Seed {seed}: saved splits do not match the accounts")

            splits = {name: np.flatnonzero(saved.split == name) for name in ("train", "validation", "test")}

        indices = np.sort(np.concatenate(list(splits.values())))

        if not np.array_equal(indices, np.arange(len(ids))):
            raise ValueError(f"Seed {seed}: splits overlap or omit accounts")

        assignments = np.empty(len(ids), dtype=object)

        for name, rows in splits.items():
            assignments[rows] = name

        runtime = {}
        x = features(ids, transfers, runtime=runtime)

        if x.columns.tolist() != BASIC + NETWORK or x.shape != (len(ids), 28):
            raise ValueError(f"Seed {seed}: unexpected predictor columns or row count")

        table = pd.DataFrame({"seed": seed, "account_id": ids, "split": assignments})
        yield seed, x, labels, splits, table, runtime["graph_seconds"]


def prepare_data(save_correlations=False):
    root = Path(__file__).resolve().parent
    tables = []
    correlations = {}
    pairs = list(combinations(BASIC + NETWORK, 2))

    for seed, x, _, splits, table, _ in load_simulations(root):
        tables.append(table)
        print(f"Seed {seed}: audited {len(x):,} accounts and {x.shape[1]} predictors")

        if save_correlations:
            train = x.iloc[splits["train"]]
            matrix = train.corr(method="spearman")
            correlations[f"seed_{seed}"] = [matrix.at[left, right] for left, right in pairs]
            print(f"Seed {seed}: computed correlations from {len(train):,} training accounts")

    assignments = pd.concat(tables, ignore_index=True)
    output = root / "output"
    output.mkdir(exist_ok=True)
    path = output / "splits.csv"

    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), assignments)
        print("Saved splits match")
    else:
        assignments.to_csv(path, index=False)
        print("Saved output/splits.csv")

    if save_correlations:
        results = pd.DataFrame(pairs, columns=["feature_1", "feature_2"]).assign(**correlations)
        results.to_csv(output / "correlations.csv", index=False, float_format="%.6f")
        print("Saved output/correlations.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--correlations", action="store_true", help="Save training-set Spearman correlations")
    prepare_data(save_correlations=parser.parse_args().correlations)
