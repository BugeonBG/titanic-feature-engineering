# Titanic Feature Engineering Pipeline

Titanic 생존 예측 데이터로 결측치 처리, 인코딩, 스케일링, 파생 변수, 변수 선택 전략에 따른 성능을 비교한 실험입니다.

## 실행 방법
1. `titanic_feature_engineering.ipynb`를 Google Colab에서 엽니다.
2. 런타임 → 모두 실행

데이터는 노트북에서 URL로 바로 불러옵니다 (Kaggle Titanic train.csv, 891행).

## 사용 라이브러리
pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, lightgbm, shap, flaml

## 실험 구성
| 실험 | 결측치 처리 | 인코딩 | 스케일링 | Feature Selection |
|---|---|---|---|---|
| Base | 없음 | 없음 | 없음 | 없음 |
| Exp-1 | Mean | One-Hot | Standard | X |
| Exp-2 | Median | Label | MinMax | O (Top 10) |
| Exp-3 | Most Frequent | One-Hot | Robust | O (Top 10) |

모델: Logistic Regression, Random Forest, XGBoost, LightGBM

추가: Pipeline, GridSearchCV, SHAP, AutoML(FLAML) 비교, Feature Importance 시각화
