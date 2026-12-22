
import unittest
import pandas as pd
from pathlib import Path


class TestExplainableAI(unittest.TestCase):

    def test_shap_csv_exists(self):
        file_path = Path(
            "data/processed/shap_feature_importance.csv"
        )
        self.assertTrue(file_path.exists())

    def test_shap_csv_content(self):
        file_path = "data/processed/shap_feature_importance.csv"

        df = pd.read_csv(file_path)

        self.assertFalse(df.empty)
        self.assertIn("Feature", df.columns)
        self.assertIn("Mean Absolute SHAP Value", df.columns)

    def test_shap_chart_exists(self):
        file_path = Path(
            "data/processed/shap_feature_importance.png"
        )
        self.assertTrue(file_path.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
