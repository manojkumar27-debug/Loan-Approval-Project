import unittest

import numpy as np
import pandas as pd

from data_loader import generate_synthetic_data
from preprocessing import clean_data_for_export


class CleanedExportTests(unittest.TestCase):
    def test_export_removes_duplicates_and_imputes_without_losing_missing_flags(self):
        data = generate_synthetic_data(120)
        data.loc[0, "F09_CIBIL_Score"] = np.nan
        data.loc[1, "F05_Monthly_Income"] = -1
        data.loc[2, "F53_Savings_to_Income_Ratio"] = np.nan
        data = pd.concat([data, data.iloc[[3]]], ignore_index=True)
        expected_income = data.drop_duplicates().loc[
            lambda frame: frame.index != 1, "F05_Monthly_Income"
        ].median()

        cleaned = clean_data_for_export(data)
        round_trip = clean_data_for_export(cleaned)

        self.assertEqual(len(cleaned), 120)
        self.assertFalse(cleaned.isna().any().any())
        self.assertEqual(cleaned.loc[0, "F10_CIBIL_Missing_Flag"], 1)
        self.assertEqual(cleaned.loc[1, "F10_CIBIL_Missing_Flag"], 0)
        self.assertEqual(round_trip.loc[0, "F10_CIBIL_Missing_Flag"], 1)
        self.assertEqual(
            cleaned.loc[1, "F05_Monthly_Income"],
            expected_income,
        )


if __name__ == "__main__":
    unittest.main()
