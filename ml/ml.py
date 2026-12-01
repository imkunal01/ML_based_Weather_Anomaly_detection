"""Machine learning anomaly detection model for Automatic Weather Stations (AWS)."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

FEATURES = ["temp", "humidity", "pressure", "wind", "rain"]
REQUIRED_COLUMNS = ["timestamp", "temp", "humidity", "pressure", "wind", "rain"]

MODEL_PATH = Path(__file__).parent / "ml_model.joblib"
DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "data" / "history.csv"

_MODEL_CACHE = None


def _get_model():
    """Load the model and scaler lazily from disk and cache them in memory."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Run python ml.py first to train the model")
        _MODEL_CACHE = joblib.load(MODEL_PATH)
    return _MODEL_CACHE


def train(csv_path=DEFAULT_CSV_PATH, contamination=0.002):
    """Train StandardScaler and IsolationForest on historical data, then save model."""
    global _MODEL_CACHE
    df = pd.read_csv(csv_path)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[FEATURES])

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
    )
    model.fit(X_scaled)

    joblib.dump((scaler, model), MODEL_PATH)
    _MODEL_CACHE = (scaler, model)


def predict(df):
    """Detect anomalies in weather records and return copy with is_anomaly and score columns."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    for col in FEATURES:
        if pd.api.types.is_bool_dtype(df[col]) or not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Feature '{col}' contains non-numeric values")
        if df[col].isna().any():
            raise ValueError(f"Feature '{col}' contains NaN values")

    scaler, model = _get_model()

    result_df = df.copy()
    X_scaled = scaler.transform(result_df[FEATURES])
    raw_predictions = model.predict(X_scaled)
    scores = -model.score_samples(X_scaled)

    result_df["is_anomaly"] = bool(False)  # initialize / type safety
    out_of_bounds = (
        (result_df["temp"] < -15) | (result_df["temp"] > 60)
        | (result_df["humidity"] < 0) | (result_df["humidity"] > 100)
        | (result_df["pressure"] < 800) | (result_df["pressure"] > 1100)
        | (result_df["wind"] < 0) | (result_df["wind"] > 90)
        | (result_df["rain"] < 0) | (result_df["rain"] > 500)
        | ((result_df["rain"] > 2.0) & (result_df["humidity"] < 50.0))
    )
    result_df["is_anomaly"] = (raw_predictions == -1) | out_of_bounds
    result_df["score"] = scores.astype(float)
    result_df["anomaly_reason"] = _build_anomaly_reasons(result_df)

    return result_df


def _build_anomaly_reasons(df):
    """Return a Series of human-readable anomaly reasons for each row."""
    reasons = []
    for _, row in df.iterrows():
        if not row["is_anomaly"]:
            reasons.append("")
            continue
        parts = []
        if row["temp"] > 60:
            parts.append("Extreme heat (> 60 °C)")
        elif row["temp"] < -15:
            parts.append("Extreme cold (< -15 °C)")
        if row["humidity"] < 0 or row["humidity"] > 100:
            parts.append("Humidity out of range (0–100%)")
        if row["pressure"] < 800 or row["pressure"] > 1100:
            parts.append("Pressure out of range (800–1100 hPa)")
        if row["wind"] < 0 or row["wind"] > 90:
            parts.append("Extreme wind (> 90 km/h)")
        if row["rain"] < 0 or row["rain"] > 500:
            parts.append("Rain out of range (0–500 mm)")
        if row["rain"] > 2.0 and row["humidity"] < 50.0:
            parts.append("Heavy rain in dry air (rain > 2 mm & humidity < 50%)")
        if not parts:
            parts.append("Out-of-distribution ML pattern")
        reasons.append("; ".join(parts))
    return pd.Series(reasons, index=df.index)


if __name__ == "__main__":
    train()
    print(f"model saved to {MODEL_PATH}")
