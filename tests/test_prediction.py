
import unittest
import pandas as pd
from pathlib import Path

from src.predict import predict_traffic


class TestPrediction(unittest.TestCase):

    def test_prediction_output(self):
        input_file = "data/raw/CICIDS2017.csv"

        result = predict_traffic(input_file)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 61381)

        required_columns = [
            "Predicted Attack",
            "Confidence (%)",
            "Risk Level"
        ]

        for column in required_columns:
            self.assertIn(column, result.columns)

    def test_prediction_file_exists(self):
        self.assertTrue(
            Path("models/random_forest_model.pkl").exists()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
