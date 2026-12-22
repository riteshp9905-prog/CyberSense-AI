
import unittest
import pandas as pd
from io import BytesIO

from src.validate_dataset import validate_dataset


class TestDatasetValidation(unittest.TestCase):

    def test_valid_dataset(self):
        with open("data/raw/CICIDS2017.csv", "rb") as file:
            uploaded_file = BytesIO(file.read())

        uploaded_file.name = "CICIDS2017.csv"

        is_valid, errors, warnings = validate_dataset(uploaded_file)

        self.assertTrue(is_valid, f"Validation failed: {errors}")

    def test_invalid_file_extension(self):
        uploaded_file = BytesIO(b"some test data")
        uploaded_file.name = "test.txt"

        is_valid, errors, warnings = validate_dataset(uploaded_file)

        self.assertFalse(is_valid)
        self.assertTrue(len(errors) > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
