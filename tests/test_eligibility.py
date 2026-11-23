import tempfile
import unittest
from pathlib import Path

from data_loader import generate_synthetic_data, normalize_schema
from eligibility import predict_eligibility, train_eligibility_model


class EligibilityWorkflowTests(unittest.TestCase):
    def test_normalize_schema_accepts_unlabeled_applicants(self):
        applicants = generate_synthetic_data(120).drop(
            columns=["Loan_Status", "Default_Risk"]
        )

        normalized = normalize_schema(applicants, require_targets=())

        self.assertEqual(len(normalized), 120)
        self.assertIn("F08_City_Tier_Risk_Score", normalized)
        self.assertNotIn("Loan_Status", normalized)

    def test_model_scores_unlabeled_applicant_batch(self):
        data = generate_synthetic_data(150)
        applicants = data.drop(columns=["Loan_Status", "Default_Risk"]).iloc[:5]

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            training_csv = root / "training.csv"
            applicants_csv = root / "applicants.csv"
            model_path = root / "eligibility.joblib"
            output_path = root / "predictions.csv"
            data.to_csv(training_csv, index=False)
            applicants.to_csv(applicants_csv, index=False)

            artifact = train_eligibility_model(training_csv, model_path)
            predictions = predict_eligibility(
                applicants_csv, model_path, output_path
            )

            self.assertEqual(artifact["training_rows"], 150)
            self.assertEqual(len(predictions), 5)
            self.assertTrue(predictions["approval_probability"].between(0, 1).all())
            self.assertTrue(output_path.is_file())
            self.assertTrue(
                set(predictions["predicted_eligibility"]).issubset(
                    {"Eligible", "Not eligible"}
                )
            )


if __name__ == "__main__":
    unittest.main()
