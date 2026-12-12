from pathlib import Path
import pandas as pd

REQUIRED_TARGET = "final_score"

def load_sample_data():
    path = Path(__file__).resolve().parents[1] / "data" / "sample_students.csv"
    return pd.read_csv(path)

def validate_data(df):
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("The uploaded dataset is empty or invalid.")
    if REQUIRED_TARGET not in df.columns:
        raise ValueError(f"Dataset must contain a '{REQUIRED_TARGET}' target column.")
    if len(df) < 30:
        raise ValueError("Please provide at least 30 student records for a meaningful split.")
    return df.copy()

def prepare_data(df):
    df = validate_data(df)
    df = df.dropna(subset=[REQUIRED_TARGET])
    y = pd.to_numeric(df[REQUIRED_TARGET], errors="coerce")
    X = df.drop(columns=[REQUIRED_TARGET]).copy()
    valid = y.notna()
    X, y = X.loc[valid], y.loc[valid]
    if X.empty:
        raise ValueError("No usable rows remain after cleaning.")
    # Convert numeric-looking object columns to numeric when possible.
    for col in X.columns:
        if X[col].dtype == "object":
            converted = pd.to_numeric(X[col], errors="coerce")
            if converted.notna().mean() > 0.9:
                X[col] = converted
    X = X.dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise ValueError("At least one feature column is required.")
    return X, y
