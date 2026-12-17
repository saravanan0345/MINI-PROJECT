import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app


def valid_frame():
    return pd.DataFrame([{
        "donation_id": "DON-0001", "donor_ref": "DNR-0001",
        "campaign": "Clean Water", "donation_date": "2025-01-15",
        "amount": 500.00, "donor_type": "individual", "first_time": "yes",
    }])


class TestDonationApp(unittest.TestCase):
    def test_normal_upload_cleaning(self):
        cleaned = app.clean_donation_data(valid_frame())
        self.assertEqual(len(cleaned), 1)
        self.assertTrue(cleaned.iloc[0]["first_time"])

    def test_empty_upload(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            app.clean_donation_data(pd.DataFrame())

    def test_missing_columns(self):
        frame = valid_frame().drop(columns=["campaign"])
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            app.clean_donation_data(frame)

    def test_extra_columns_rejected(self):
        frame = valid_frame().assign(secret_field="x")
        with self.assertRaisesRegex(ValueError, "Unexpected columns"):
            app.clean_donation_data(frame)

    def test_invalid_amount(self):
        frame = valid_frame().astype({"amount": "object"})
        frame.loc[0, "amount"] = "not-a-number"
        with self.assertRaisesRegex(ValueError, "amount"):
            app.clean_donation_data(frame)

    def test_missing_campaign(self):
        frame = valid_frame()
        frame.loc[0, "campaign"] = ""
        with self.assertRaisesRegex(ValueError, "Missing values|Campaign"):
            app.clean_donation_data(frame)

    def test_invalid_date(self):
        frame = valid_frame()
        frame.loc[0, "donation_date"] = "yesterday"
        with self.assertRaisesRegex(ValueError, "date"):
            app.clean_donation_data(frame)

    def test_invalid_donor_type(self):
        frame = valid_frame()
        frame.loc[0, "donor_type"] = "foundation"
        with self.assertRaisesRegex(ValueError, "individual or corporate"):
            app.clean_donation_data(frame)

    def test_first_repeat_and_corporate_counts(self):
        frame = pd.concat([valid_frame(), valid_frame()], ignore_index=True)
        frame.loc[0, "donation_id"] = "DON-0001"
        frame.loc[1, "donation_id"] = "DON-0002"
        frame.loc[1, "first_time"] = "no"
        frame.loc[1, "donor_type"] = "corporate"
        cleaned = app.clean_donation_data(frame)
        stats = app.calculate_analytics(cleaned)
        self.assertEqual(stats["first_count"], 1)
        self.assertEqual(stats["repeat_count"], 1)
        self.assertEqual(stats["corporate_count"], 1)

    def test_api_failure_is_clear(self):
        class FailingGroq:
            def __init__(self, api_key):
                raise RuntimeError("mock API failure")
        with patch.object(app, "Groq", FailingGroq):
            with self.assertRaises(Exception) as context:
                app.call_groq_chat("system", "user", "test-key")
            message = app.groq_error_message(context.exception)
            self.assertIn("could not be completed", message)

    def test_letter_validator_rejects_numbers_and_masking(self):
        self.assertFalse(app.validate_ai_letter_text("Thank you for your support on 2025."))
        self.assertTrue(app.validate_ai_letter_text("Thank you for your generous support."))
        self.assertEqual(app.mask_donor_ref("DNR-0001"), "DNR-****")

    def test_letter_places_exact_values_and_no_ai_digits(self):
        cleaned = app.clean_donation_data(valid_frame())
        row = cleaned.iloc[0]
        letter = app.build_thank_you_letter(row, "Thank you for helping our community thrive.")
        self.assertIn("₹500.00", letter)
        self.assertIn("Clean Water", letter)
        self.assertIn("DNR-****", letter)

    def test_prompt_improvement_rerun(self):
        prompt_path = ROOT / "prompts" / "prompts.md"
        prompt_text = prompt_path.read_text(encoding="utf-8")
        self.assertIn("Never output digits", prompt_text)
        first_output = "Thank you for the wonderful support."
        improved_output = app.build_thank_you_letter(valid_frame().iloc[0], first_output)
        self.assertNotIn("2025", improved_output)
        self.assertIn("₹500.00", improved_output)

    def test_clean_api_key_normalization(self):
        self.assertEqual(app._clean_api_key('  "gsk_test_key"  '), "gsk_test_key")
        self.assertEqual(app._clean_api_key("'Bearer gsk_test_key'"), "gsk_test_key")
        self.assertEqual(app._clean_api_key("Bearer gsk_test_key "), "gsk_test_key")
        self.assertEqual(app._clean_api_key('GROQ_API_KEY="gsk_test_key"'), "gsk_test_key")


if __name__ == "__main__":
    unittest.main()
