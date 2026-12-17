import tempfile
import unittest
from pathlib import Path

from data_loader import generate_synthetic_data, normalize_schema
from eligibility import (
    predict_eligibility,
    predict_eligibility_dataframe,
    train_eligibility_model,
)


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
            self.assertIn("rejection_reason", predictions)
            self.assertIn("default_probability", predictions)
            self.assertIn("recommended_interest_rate_pct", predictions)
            self.assertTrue(
                predictions["default_probability"].between(0, 1).all()
            )
            self.assertTrue(
                predictions.loc[
                    predictions["recommended_interest_rate_pct"].notna(),
                    "recommended_interest_rate_pct",
                ].between(8, 28).all()
            )

            rejected = predict_eligibility_dataframe(
                applicants, artifact, threshold=1.0
            )
            self.assertTrue(
                rejected["predicted_eligibility"].eq("Not eligible").all()
            )
            self.assertTrue(
                rejected["rejection_reason"]
                .str.contains("Model factors lowering score:")
                .all()
            )

            legacy_artifact = {
                key: value for key, value in artifact.items()
                if key != "default_model"
            }
            legacy_results = predict_eligibility_dataframe(
                applicants, legacy_artifact
            )
            self.assertTrue(legacy_results["default_probability"].isna().all())
            self.assertTrue(
                legacy_results["pricing_status"]
                .str.startswith("Unavailable:")
                .all()
            )


if __name__ == "__main__":
    unittest.main()
