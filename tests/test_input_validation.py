import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from input_validation import validate_input

class InputValidationTests(unittest.TestCase):
    def test_valid(self):
        self.assertTrue(validate_input(2, 20.0, 0))
    def test_invalid_weekday(self):
        with self.assertRaises(ValueError): validate_input(8, 20.0, 0)
    def test_invalid_rain(self):
        with self.assertRaises(ValueError): validate_input(2, 20.0, 2)
    def test_missing_temperature(self):
        with self.assertRaises(ValueError): validate_input(2, None, 0)
    def test_non_numeric_temperature(self):
        with self.assertRaises(ValueError): validate_input(2, "warm", 0)

if __name__ == "__main__":
    unittest.main()
