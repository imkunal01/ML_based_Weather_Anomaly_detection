from django.test import TestCase
import pandas as pd
from detector.services import run_prediction


class AnomalyDetectionRulesTests(TestCase):
    def test_normal_and_faulty_readings(self):
        df = pd.DataFrame([
            {"timestamp": "2026-01-01T12:00", "temp": 22.3, "humidity": 65.0, "pressure": 1013.0, "wind": 8.0, "rain": 0.0},
            {"timestamp": "2026-01-01T13:00", "temp": 20.0, "humidity": 85.0, "pressure": 1008.0, "wind": 12.0, "rain": 2.5},
            {"timestamp": "2026-01-01T14:00", "temp": -5.0, "humidity": 75.0, "pressure": 1018.0, "wind": 10.0, "rain": 0.0},
            {"timestamp": "2026-01-01T15:00", "temp": -24.6, "humidity": 92.2, "pressure": 1004.8, "wind": 15.3, "rain": 2.7},
            {"timestamp": "2026-01-01T16:00", "temp": 31.7, "humidity": 58.2, "pressure": 1010.2, "wind": 167.8, "rain": 0.0},
            {"timestamp": "2026-01-01T17:00", "temp": 22.1, "humidity": 17.3, "pressure": 1009.5, "wind": 7.6, "rain": 34.9},
        ])
        for mode in ("iforest", "lstm"):
            res = run_prediction(df, model_choice=mode)
            self.assertEqual(list(res["is_anomaly"]), [False, False, False, True, True, True])
            self.assertIn("Extreme cold", res.loc[3, "anomaly_reason"])
            self.assertIn("Extreme wind", res.loc[4, "anomaly_reason"])
            self.assertIn("Heavy rain in dry air", res.loc[5, "anomaly_reason"])
