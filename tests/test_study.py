import unittest

import numpy as np
import pandas as pd

from study import features, ranking_metrics, split_accounts, strict_labels, validate_data


def small_transfers():
    return pd.DataFrame({"step": [0, 3, 2, 7], "nameOrig": [1, 1, 2, 3],
                         "nameDest": [2, 2, 1, 1], "amount": [10., 20., 5., 999.]})


class StudyTests(unittest.TestCase):
    def test_strict_labels(self):
        self.assertEqual(strict_labels([True, "false", "TRUE"]).tolist(), [1, 0, 1])

        for labels in (["unknown"], [None], [1], [float("nan")]):
            with self.assertRaises(ValueError):
                strict_labels(labels)

    def test_invalid_transfers(self):
        accounts = pd.DataFrame({"ACCOUNT_ID": [1, 2, 3, 4], "IS_SAR": [True, False, False, False]})
        tx = small_transfers().astype({"step": float})
        validate_data(accounts, tx, 10)

        for column, value in (("nameDest", 99), ("amount", np.inf), ("step", 1.5), ("step", 10)):
            bad = tx.copy()
            bad.loc[0, column] = value

            with self.assertRaises(ValueError):
                validate_data(accounts, bad, 10)

    def test_split_is_disjoint_and_complete(self):
        labels = np.array([0] * 90 + [1] * 30)
        split = split_accounts(labels, 42)
        all_indices = np.concatenate(list(split.values()))
        self.assertEqual(sorted(all_indices), list(range(len(labels))))

        for idx in split.values():
            self.assertEqual(set(labels[idx]), {0, 1})

    def test_repeated_transfers_and_network(self):
        x = features([1, 2, 3, 4], small_transfers())
        self.assertEqual(x.loc[1, "out_count"], 2)
        self.assertEqual(x.loc[1, "out_amount"], 30)
        self.assertEqual(x.loc[1, "out_max"], 20)
        self.assertEqual(x.loc[1, "out_std"], 5)
        self.assertEqual(x.loc[1, "out_partners"], 1)
        self.assertEqual(x.loc[1, "in_partners"], 2)
        self.assertEqual(x.loc[1, "reciprocal_fraction"], .5)
        self.assertEqual(x.loc[1, "out_active_steps"], 2)
        self.assertEqual(x.loc[1, "out_span"], 4)
        self.assertEqual(x.loc[4, "out_count"], 0)
        self.assertEqual(x.loc[4, "out_span"], 0)
        self.assertEqual(x.loc[4, "inactive"], 1)

    def test_partner_amounts_and_local_connections(self):
        tx = pd.DataFrame({
            "step": [0, 3, 4, 2, 6, 8, 9],
            "nameOrig": [1, 1, 1, 2, 3, 1, 3],
            "nameDest": [2, 2, 3, 3, 1, 1, 4],
            "amount": [10., 30., 60., 15., 20., 100., 0.],
        })
        x = features([1, 2, 3, 4, 5], tx)
        self.assertEqual(x.loc[1, "out_amount"], 200)
        self.assertEqual(x.loc[1, "total_partners"], 2)
        self.assertEqual(x.loc[1, "out_repeat_ratio"], 1.5)
        self.assertEqual(x.loc[1, "in_repeat_ratio"], 1)
        self.assertAlmostEqual(x.loc[1, "out_hhi"], .52)
        self.assertAlmostEqual(x.loc[1, "out_max_share"], .6)
        self.assertAlmostEqual(x.loc[3, "in_hhi"], .68)
        self.assertAlmostEqual(x.loc[3, "in_max_share"], .8)
        self.assertEqual(x.loc[1, "mean_neighbor_degree"], 2.5)
        self.assertEqual(x.loc[1, "clustering"], 1)
        self.assertAlmostEqual(x.loc[3, "clustering"], 1 / 3)
        self.assertEqual(x.loc[4, "in_partners"], 1)
        self.assertEqual(x.loc[4, "in_repeat_ratio"], 1)
        self.assertEqual(x.loc[4, "in_max_share"], 0)
        self.assertEqual(x.loc[4, "in_hhi"], 0)
        self.assertEqual(x.loc[4, "inactive"], 0)
        self.assertEqual(x.loc[5, "mean_neighbor_degree"], 0)

    def test_labels_do_not_change_features(self):
        tx = small_transfers()
        expected = features([1, 2, 3, 4], tx)
        tx["IS_SAR"] = [True, False, True, False]
        tx["isSAR"] = [False, True, False, True]
        tx["alertID"] = [8, 7, 6, 5]
        tx["oldbalanceOrig"] = [100, 200, 300, 400]
        pd.testing.assert_frame_equal(expected, features([1, 2, 3, 4], tx))

    def test_empty_and_self_transfers(self):
        tx = small_transfers().iloc[:0]
        x = features([1, 2], tx)
        self.assertTrue(np.isfinite(x.to_numpy()).all())
        tx = pd.DataFrame({"step": [0], "nameOrig": [1], "nameDest": [1], "amount": [10.]})
        x = features([1, 2], tx)
        self.assertEqual(x.loc[1, "out_count"], 1)
        self.assertEqual(x.loc[1, "out_partners"], 0)

    def test_ranking_ties_and_review_budget(self):
        result = ranking_metrics([0, 1, 1, 0], [.5, .5, .2, .1], [2, 1, 3, 4], [.25, .5])
        self.assertEqual(result["hits_25"], 1)
        self.assertEqual(result["recall_25"], .5)
        self.assertEqual(result["false_alarms_50"], 1)
        self.assertAlmostEqual(result["average_precision"], (1/2 + 2/3) / 2)

    def test_degenerate_scores_and_labels(self):
        result = ranking_metrics([0, 1, 0, 1], [0, 0, 0, 0], [0, 1, 2, 3])
        self.assertEqual(result["average_precision"], .5)
        self.assertEqual(result["precision_1"], 0.)
        self.assertIsNone(ranking_metrics([0, 0], [0, 1], [1, 2])["average_precision"])
        self.assertEqual(ranking_metrics([1, 1], [0, 1], [1, 2])["average_precision"], 1.)


if __name__ == "__main__":
    unittest.main()
