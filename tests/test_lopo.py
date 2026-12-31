"""Offline checks for prompt-level validation, independent of SHAP and plotting."""
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import pandas as pd
    import sklearn  # noqa: F401
except ImportError:
    HAVE_MODEL = False
else:
    from sca.citemodel import lopo_auc
    HAVE_MODEL = True


@unittest.skipUnless(HAVE_MODEL, "requires pandas, numpy and scikit-learn")
class PromptValidation(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "prompt_id": ["A"] * 3 + ["B"] * 3,
            "scraped": [1] * 6,
            "cited": [0, 1, 0, 0, 1, 0],
            "age": [100, 200, np.nan, 2, 4, np.nan],
            "extra": [1, 2, 3, np.nan, np.nan, np.nan],
        })

    @patch("sklearn.ensemble.GradientBoostingClassifier")
    def test_both_partitions_use_only_training_medians(self, classifier):
        model = classifier.return_value
        model.predict_proba.return_value = np.full((3, 2), 0.5)
        lopo_auc(self.rows, ["age"], "trees")
        # With A held out, B's median is 3. The pooled median would be 52.
        np.testing.assert_array_equal(model.fit.call_args_list[0].args[0][:, 0], [2, 4, 3])
        np.testing.assert_array_equal(model.predict_proba.call_args_list[0].args[0][:, 0],
                                      [100, 200, 3])
        np.testing.assert_array_equal(model.fit.call_args_list[1].args[0][:, 0], [100, 200, 150])

    def test_feature_missing_throughout_training_fold(self):
        for kind in ("logistic", "trees"):
            with self.subTest(kind=kind):
                auc = lopo_auc(self.rows, ["age", "extra"], kind)
                self.assertTrue(0 <= auc <= 1)
