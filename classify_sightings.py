"""Train and evaluate the original EDA logistic-regression baseline."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


CATEGORICAL = [
    "report_type", "report_source", "weather_condition", "movement_direction", "district",
]
STRUCTURAL_MISSING = [
    "estimated_speed_kmh", "estimated_altitude_m",
    "distance_to_nearest_crime_m", "minutes_from_nearest_crime",
]
LOG_COLUMNS = ["median_report_delay_s", "location_spread_m", "distance_to_nearest_crime_m"]
OTHER_FEATURES = [
    "latitude", "longitude", "witness_count", "photo_evidence", "video_evidence",
    "audio_evidence", "web_residue_found", "police_report_linked", "crime_nearby",
    "visibility_m", "crowd_density_score",
]
INPUT_COLUMNS = list(dict.fromkeys(CATEGORICAL + STRUCTURAL_MISSING + LOG_COLUMNS + OTHER_FEATURES))


def make_features(reports, columns=None):
    """Apply the feature transforms used in the original EDA notebook."""
    features = reports[INPUT_COLUMNS].copy()
    hour = reports["timestamp"].dt.hour
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features[STRUCTURAL_MISSING] = features[STRUCTURAL_MISSING].fillna(0)
    features[LOG_COLUMNS] = np.log1p(features[LOG_COLUMNS])
    features = pd.get_dummies(features, columns=CATEGORICAL, dtype=float).astype(float)
    if columns is not None:
        features = features.reindex(columns=columns, fill_value=0)
    return features


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to sightings.csv")
    args = parser.parse_args()
    reports = pd.read_csv(args.csv_path, parse_dates=["timestamp"])

    train_all = reports.loc[reports["split"] == "train"]
    test = reports.loc[reports["split"] == "test"]
    train, validation = train_test_split(
        train_all, test_size=0.2, stratify=train_all["is_verified"], random_state=42,
    )

    train_features = make_features(train)
    validation_features = make_features(validation, train_features.columns)
    test_features = make_features(test, train_features.columns)
    scaler = StandardScaler().fit(train_features)
    model = LogisticRegression(max_iter=2000)
    model.fit(scaler.transform(train_features), train["is_verified"])

    validation_prob = model.predict_proba(scaler.transform(validation_features))[:, 1]
    thresholds = np.arange(0.20, 0.80, 0.01)
    threshold = max(
        thresholds, key=lambda t: f1_score(validation["is_verified"], validation_prob > t),
    )

    test_prob = model.predict_proba(scaler.transform(test_features))[:, 1]
    test_pred = test_prob > threshold
    target = test["is_verified"]
    print(f"Train / validation / test: {len(train):,} / {len(validation):,} / {len(test):,}")
    print(f"Features: {train_features.shape[1]}")
    print(f"Threshold selected on validation: {threshold:.2f}")
    print(f"Test F1 (verified): {f1_score(target, test_pred):.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(target, test_prob):.4f}")
    print(classification_report(target, test_pred, target_names=["unverified", "verified"]))


if __name__ == "__main__":
    main()
