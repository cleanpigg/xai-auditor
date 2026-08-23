"""Unit tests for the xai-audit CLI tool."""

import csv
import os
import tempfile
import unittest
from xai_auditor.cli.main import load_csv_data, main


class TestCLI(unittest.TestCase):
    """Test suite for CLI functions."""

    def setUp(self):
        # Create a temporary CSV file
        self.tmp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, newline=""
        )
        writer = csv.writer(self.tmp_file)
        writer.writerow(["f1", "f2", "f3", "is_default"])
        for i in range(10):
            writer.writerow([0.1 * i, 0.2 * i, 0.3 * i, i % 2])
        self.tmp_file.close()

    def tearDown(self):
        if os.path.exists(self.tmp_file.name):
            os.remove(self.tmp_file.name)

    def test_load_csv_data(self):
        X, y, names = load_csv_data(self.tmp_file.name, target_col="is_default")
        self.assertEqual(len(X), 10)
        self.assertEqual(len(X[0]), 3)
        self.assertEqual(len(y), 10)
        self.assertEqual(names, ["f1", "f2", "f3"])

    def test_cli_execution_with_quiet_flag(self):
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as out_tmp:
            out_json = out_tmp.name

        try:
            exit_code = main([
                "--data", self.tmp_file.name,
                "--target", "is_default",
                "--output", out_json,
                "--quiet",
            ])
            self.assertIn(exit_code, (0, 2))
            self.assertTrue(os.path.exists(out_json))
        finally:
            if os.path.exists(out_json):
                os.remove(out_json)


if __name__ == "__main__":
    unittest.main()
