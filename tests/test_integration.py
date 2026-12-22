
import unittest
from src.predict import predict_traffic
from src.anomaly_detection import detect_anomalies


class TestCyberSenseIntegration(unittest.TestCase):

    def test_prediction_and_anomaly_integration(self):
        input_file = "data/raw/CICIDS2017.csv"

        prediction_result = predict_traffic(input_file)
        anomaly_result = detect_anomalies(input_file)

        self.assertEqual(len(prediction_result), len(anomaly_result))

        self.assertIn(
            "Predicted Attack",
            prediction_result.columns
        )

        self.assertIn(
            "Anomaly Status",
            anomaly_result.columns
        )

        self.assertIn(
            "Anomaly Score",
            anomaly_result.columns
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
