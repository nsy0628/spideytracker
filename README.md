# Spidey Tracker 목격 제보 연구

Kaggle의 합성 목격 제보 86,631건을 바탕으로 `is_verified` 이진 분류와 결측치 복원을 실험했다.

| 실험 | 테스트 결과 |
| --- | --- |
| 기본 로지스틱 회귀 | F1 0.8489, ROC-AUC 0.8716 |
| 로그 속도와 채널별 신고 지연을 추가한 로지스틱 회귀 | F1 0.8590, ROC-AUC 0.8833 |
| 평균 검증 F1으로 선정한 MLP | 3개 시드 평균 테스트 F1 0.8858, ROC-AUC 0.9235 |
| Hybrid 결측치 복원 | 전체 테스트 복원 점수 70.87점. 동일 로지스틱 회귀의 F1은 5% 결측값을 0으로 대체했을 때 81.52%, 복원 후 84.56%, 원본에서 84.89%. |

분류 수치는 노트북에 저장된 출력 기준이다. 복원 ZIP에는 700건 테스트의 결과 CSV가 들어 있다. 표의 전체 복원 테스트 수치는 연구보고서에 기록된 17,327건 평가를 인용했다.

## 데이터 출처

[Spidey Tracker: Spiderman Dataset](https://www.kaggle.com/datasets/umuttuygurr/spidey-tracker-spiderman-dataset) v1에서 `v1/sightings.csv`를 내려받을 수 있다. Kaggle에 표시된 라이선스는 CC0이며, 연구에 사용한 원본 CSV의 SHA-256은 다음과 같다.

```text
e70b38283825ce5fc3ba7ffe3841f95f73685bbc347b35bfd8863d5953cd684f
```

노트북에는 기존 Colab의 Google Drive 입력 경로가 기록되어 있다. 실행 환경에 맞춰 해당 경로를 내려받은 CSV의 위치로 지정한다.
