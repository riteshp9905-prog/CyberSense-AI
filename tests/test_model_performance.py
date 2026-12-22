
import unittest
import pandas as pd
from pathlib import Path


class TestModelPerformance(unittest.TestCase):

    def test_performance_file_exists(self):
        self.assertTrue(
            Path("data/processed/model_performance.csv").exists()
        )

    def test_performance_metrics(self):
        df = pd.read_csv(
            "data/processed/model_performance.csv"
        )

        self.assertFalse(df.empty)
        self.assertIn("Metric", df.columns)
        self.assertIn("Value", df.columns)

    def test_classification_report_exists(self):
        self.assertTrue(
            Path("data/processed/classification_report.csv").exists()
        )

    def test_confusion_matrix_exists(self):
        self.assertTrue(
            Path("models/confusion_matrix.png").exists()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
