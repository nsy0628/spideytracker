"""기존 EDA의 로지스틱 회귀로 목격 제보의 확인 여부를 분류한다."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 범주에 숫자 순위를 부여하지 않고 범주별 0/1 열로 바꾼다.
CATEGORICAL = [
    "report_type", "report_source", "weather_condition", "movement_direction", "district",
]
# 이 네 열의 원래 빈칸은 기존 EDA와 같은 방식으로 0으로 표현한다.
# 활동 유형과 crime_nearby를 함께 쓰면 해당 없음의 맥락도 입력에 남는다.
STRUCTURAL_MISSING = [
    "estimated_speed_kmh", "estimated_altitude_m",
    "distance_to_nearest_crime_m", "minutes_from_nearest_crime",
]
# 큰 값의 간격을 줄이는 log1p를 사용한다. 이 변환에서 0은 0으로 남는다.
LOG_COLUMNS = ["median_report_delay_s", "location_spread_m", "distance_to_nearest_crime_m"]
OTHER_FEATURES = [
    "latitude", "longitude", "witness_count", "photo_evidence", "video_evidence",
    "audio_evidence", "web_residue_found", "police_report_linked", "crime_nearby",
    "visibility_m", "crowd_density_score",
]
# 사용할 열만 고르고 중복을 제거한다. 정답과 행 식별자는 모델에 전달하지 않는다.
# 제외하는 열은 다음과 같다.
# - is_verified와 verification_status는 정답 정보다. is_verified만 학습 정답으로 쓴다.
# - sighting_id는 행 식별자이고 split은 데이터 분할에만 사용한다.
# - unique_source_count는 witness_count와 거의 같은 정보를 담아 제외한다.
# - borough와 h3_cell은 제외하고, district의 원-핫과 위도·경도를 사용한다.
# - nearest_crime_id는 빼고, 범죄 유무·거리·시간 차는 사용한다.
# - mean_photo_quality는 빼고, 사진 존재 여부인 photo_evidence를 사용한다.
# - tracker_confidence는 이 기준 모델에서 사용하지 않는다.
# timestamp는 아래 함수에서 시간의 sin/cos 두 열을 만드는 데만 사용한다.
INPUT_COLUMNS = list(dict.fromkeys(CATEGORICAL + STRUCTURAL_MISSING + LOG_COLUMNS + OTHER_FEATURES))


def make_features(reports, columns=None):
    """원본 목격 기록을 기존 EDA와 같은 분류 입력으로 변환한다."""
    features = reports[INPUT_COLUMNS].copy()
    # 23시와 0시가 숫자로는 멀지만 실제 시간대는 가깝도록 원 위에 배치한다.
    hour = reports["timestamp"].dt.hour
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    # 0 대체는 이 기준 분류기의 입력 표현이다. 5% 누락 실험의 복원 과정은 별도다.
    features[STRUCTURAL_MISSING] = features[STRUCTURAL_MISSING].fillna(0)
    features[LOG_COLUMNS] = np.log1p(features[LOG_COLUMNS])
    features = pd.get_dummies(features, columns=CATEGORICAL, dtype=float).astype(float)
    # 검증·테스트 입력의 열과 순서를 학습에 맞춘다.
    # 입력에 없는 학습 범주의 열을 0으로 채우고, 학습에 없는 범주 열은 제거한다.
    if columns is not None:
        features = features.reindex(columns=columns, fill_value=0)
    return features


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to sightings.csv")
    args = parser.parse_args()
    reports = pd.read_csv(args.csv_path, parse_dates=["timestamp"])

    # Kaggle 테스트는 마지막에 쓰고, Kaggle 학습 데이터 20%를 검증용으로 떼어 둔다.
    # stratify로 두 집합에 is_verified의 0/1 비율을 비슷하게 유지한다.
    train_all = reports.loc[reports["split"] == "train"]
    test = reports.loc[reports["split"] == "test"]
    train, validation = train_test_split(
        train_all, test_size=0.2, stratify=train_all["is_verified"], random_state=42,
    )

    train_features = make_features(train)
    validation_features = make_features(validation, train_features.columns)
    test_features = make_features(test, train_features.columns)
    # 평균과 표준편차는 학습에서만 구한다. 검증과 테스트에도 같은 통계를 사용한다.
    scaler = StandardScaler().fit(train_features)
    # 기존 실험과 비교할 수 있도록 같은 로지스틱 회귀 설정을 사용한다.
    model = LogisticRegression(max_iter=2000)
    model.fit(scaler.transform(train_features), train["is_verified"])

    # 클래스 1(확인 제보)의 확률로 검증 F1이 가장 높은 임계값을 고른다.
    validation_prob = model.predict_proba(scaler.transform(validation_features))[:, 1]
    thresholds = np.arange(0.20, 0.80, 0.01)
    threshold = max(
        thresholds, key=lambda t: f1_score(validation["is_verified"], validation_prob > t),
    )

    # 테스트에는 고정한 임계값을 적용한다. ROC-AUC는 판정 대신 원 확률로 계산한다.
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
