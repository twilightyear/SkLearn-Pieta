# Project-Pieta

### 1. Overview

- 본 프로젝트는 군 복무 중 서로 다른 부대 동기들과 함께 **사이버 지식 정보방(사지방)** 환경에서 간단하게 만들어본 토이 팀 프로젝트다.

### 2. Tech Stack

- **Figma**
- **Scikit-Learn**
- **Pandas**
- **Numpy**

### 3. Goal of this project

- 본 프로젝트를 진행한 환경상, 시도와 경험이라는 것에 의의를 두고 제한된 시간과 상황 속에서 프로젝트를 진행했다.
- 이 프로젝트를 진행하며 매우 제한된 상황 속에서의 기획 및 역할 분담. 그리고 주기적인 회의를 통한 프로젝트의 진행 그 자체가 잘 마무리 될 수 있을 수 있도록 하는 것이 목표였다.

### 4. CI/CD
- 개발 환경상 **CI/CD** **파이프라인** 구축에 현실적인 어려움이 존재했다. 그렇기에 **Git Commit** 과 같은 작업은 전부 수동으로 처리했다.

---

  ## **Logical Flow Design**
    
<img width="600" height="400" alt="제목을 입력해주세요_-001" src="https://github.com/user-attachments/assets/3800d28b-b7fa-4ad6-926e-beebb222d3c1" />

  ## **Physical Model Design**
  
<img width="600" height="400" alt="제목을-입력해주세요_-001" src="https://github.com/user-attachments/assets/79ce7f3b-b3df-4e7c-aa77-e3b0074cd28d" />
 
  ## **Web Viewer Design**
  
<img width="1920" height="1199" alt="Container" src="https://github.com/user-attachments/assets/7da76fde-878a-4642-a481-999c1c38016e" />

  ## System Initialization

  ### 클래스 생성자(**init**)
  
  - **self.model** : 학습된 머신러닝 모델을 저장할 변수, 초기값은 None
  - **self.feature_columns** : 모델 입력에 사용할 17개 피처 컬럼명을 저장할 리스트, 초기값은 None
  - **self.target_diseases** : 예측 대상인 8개 질병명을 저장하는 리스트
    - **heat_stroke, respiratory_infection, cardiovascular_stress, dehydration**
    - **asthma_attack, skin_infection, pneumonia_risk, diabetes_complication**

  ## **Data Pre-Processing**

  ### **prepare_data()** 함수 흐름

  - **입력** : **soldier_data** (딕셔너리 리스트 - 각 병사의 원시 데이터)
  - **출력** : **processed_df** (전처리 완료된 **pandas DataFrame** )

  ### **DataFrame** 변환

  - 딕셔너리 리스트를 **pandas DataFrame** 으로 변환하여 행렬 구조의 데이터로 만듦

  ### 피처 컬럼 정의

  - **self.feature_columns** 에 **17** 개 피처를 정의:

    - **환경 변수(3개)** : **env_temperature, env_humidity, env_air_quality**
    - **생체 정보(3개)** : **body_temperature, heart_rate, oxygen_saturation**
    - **기존 질병(7개)** : **existing_asthma, existing_diabetes, existing_hypertension, existing_heart_disease, existing_respiratory, existing_skin_condition, existing_allergy**
    - **추가 요소(4개)** : **age, bmi, stress_level, sleep_hours, exercise_intensity**

  ### 결측치 처리( **handle_missing_values** )

  - **numeric_cols**: 수치형 변수 리스트 (체온, 심박수, 산소포화도, 나이, BMI)
  - **binary_cols**: 바이너리 변수 리스트 (existing\_로 시작하는 모든 질병 컬럼)
  - 수치형은 중앙값으로, 바이너리는 0으로 결측치 채움

  ### 이상치 처리( **handle_outliers** )

  - **outlier_ranges** : 각 생체정보의 허용 범위를 정의한 딕셔너리
    - 체온 : **35.0~42.0℃** , 심박수: **40~200bpm** , 산소포화도: **70~100%**
  - **clip** 함수로 범위를 벗어나는 값을 경계값으로 조정

  ### 피처 스케일링( **feature_scaling** )

  - 현재는 원본 데이터를 그대로 반환 (랜덤포레스트는 스케일에 민감하지 않음)

## 위험도 규칙 생성

  ### **create_risk_rules()** 함수 흐름

  - **입력** : **df** (전처리된 **DataFrame** )
  - **출력** : **risk_labels** ( **numpy array** , **shape** : 병사 수 × 8개 질병)

  ### 반복문 구조

  - **risk_labels** : 모든 병사의 위험도를 저장할 빈 리스트
  - **diseases_risk** : 각 병사별 **8** 개 질병의 위험도를 저장하는 리스트 ( **0** 으로 초기화)

  ### 각 질병별 위험도 계산 로직

  - **열사병**  (고온 + 고습) 또는 고체온 조건 확인
  - **호흡기감염** : 기존 호흡기 질환 + (고습 또는 저산소포화도)
  - **심혈관스트레스** : 기존 심혈관 질환 + (빈맥 또는 서맥)
  - **탈수** : (고온 + 저습) + 빈맥
  - **천식발작** : 기존 천식 + (나쁜 공기질 또는 저산소포화도)
  - **피부감염** : 기존 피부질환 + (고습 + 고온)
  - **폐렴위험** : 기존 호흡기 질환 + (고체온 + 저산소포화도)
  - **당뇨합병증** : 기존 당뇨 + (고스트레스 또는 수면부족)

  ### 추가 위험 조건

  - **극심한 저산소증** **(90% 미만)** : 호흡기감염, 폐렴위험 자동 위험 설정
  - **고열** **(38.5℃ 초과)** : 열사병, 호흡기감염 자동 위험 설정


## 모델 학습

  ### **train_model()**

  - **입력** : **soldier_data** (학습용 병사 데이터)

  ### 데이터 준비

  - **processed_df** : **prepare_data()** 로 전처리된 **DataFrame**
  - **X** : **feature_columns** 에 해당하는 피처만 선택한 입력 데이터
  - **y** : **create_risk_rules()** 로 생성한 위험도 레이블

  ### 모델 정의

  - **base_classifier** : **RandomForestClassifier** 객체
    - **n_estimators=100** : **100** 개의 결정트리
    - **max_depth=10** : 최대 깊이 **10** (과적합 방지)
    - **random_state=42** : 재현성을 위한 시드 고정
  - **self.model** : **MultiOutputClassifier** 로 감싼 다중 출력 분류기

  ### 학습 실행

  - **fit()** 메서드로 **X** 와 **y** 를 사용하여 모델 학습
  - 각 질병별로 독립적인 분류기가 동시에 학습됨

## 예측 수행 단계

  ### **predict_diseases()**

  - **입력** : **new_soldier_data** (새 병사의 딕셔너리 데이터)
  - **출력** : **result** (예측 결과를 담은 딕셔너리)

  ### 사전 검사

  - **self.model** 이 **None** 인지 확인 (학습 여부 검사)

  ### 입력 데이터 처리

  - **input_df** : **prepare_data()** 로 전처리된 **DataFrame**
  - **X_new** : **feature_columns** 에 해당하는 피처 데이터

  ### 예측 실행

  - **predictions** : **predict()** 로 얻은 **0/1** 이진 예측값 ( **8개** 질병)
  - **prediction_probs** : **predict_proba()** 로 얻은 각 질병별 확률값

  ### 결과 구조화

  - **result** : 결과를 담을 딕셔너리
    - **soldier_id** : 병사 이름
    - **vital_signs** : 3가지 생체정보 (체온, 심박수, 산소포화도)
    - **predicted_risks** : 상세 위험도 정보 리스트
    - **high_risk_diseases** : 고위험 질병명 리스트
    - **recommendations** : 권장사항 리스트

  ### 위험 질병 처리

  - **predictions** 에서 **1** 로 예측된 질병들만 처리
  - 각 질병의 확률값을 계산하여 **predicted_risks** 에 추가
  - 질병명을 **high_risk_diseases** 에 추가

## 권장사항 생성 단계

  ### **generate_recommendations()** 함수 흐름
  
  - **입력** : **high_risk_diseases** (고위험 질병 리스트), **vital_signs** (생체정보 딕셔너리)
  - **출력** : **recommendations** (권장사항 리스트)

  ### 생체정보 기반 권장사항

  - **체온 검사** **38℃** 초과 시 고열 경고, **36℃** 미만 시 저체온 경고
  - **심박수 검사** : **100bpm** 초과 시 빈맥 경고, **60bpm** 미만 시 서맥 경고
  - **산소포화도 검사** : **90%** 미만 시 심각한 경고, **95%** 미만 시 주의 경고
  
  ### 질병별 권장사항

  - **disease_recommendations**: 각 질병에 대한 구체적 대응 방안을 담은 딕셔너리
  - **high_risk_diseases** 리스트의 각 질병에 대해 해당 권장사항을 추가

  ### 기본 메시지

  - 권장사항이 없으면 **"정상"** 메시지 제공

## 전체 실행 흐름 (example_usage)
  
  ### 초기화
  
  - **predictor**  **MilitaryDiseasePredictor** 객체 생성
  
  ### 샘플 데이터 준비
  
  - **sample_data** : 학습용 병사 데이터 리스트 (딕셔너리들의 리스트)
  
  ### 모델 학습
  
  - **train_model(sample_data)** 호출하여 전체 학습 파이프라인 실행
  
  ### 새 병사 예측
  
  - **new_soldier**: 예측 대상 병사의 데이터 (딕셔너리)
  - **result**: **predict_diseases(new_soldier)** 호출하여 예측 결과 획득
  
  ### 결과 출력
  
  - **result** 딕셔너리의 각 요소를 형식에 맞춰 콘솔에 출력


## 핵심 데이터 흐름 요약

**원시 데이터 → DataFrame 변환 → 피처 선택 → 결측치/이상치 처리 → 위험도 규칙 적용 → 모델 학습 → 새 데이터 입력 → 전처리 → 예측 → 결과 해석 → 권장사항 생성 → 최종 출력**

학습용 데이터 형식

<div class="colorscripter-code" style="color:#010101;font-family:Consolas, 'Liberation Mono', Menlo, Courier, monospace !important; position:relative !important;overflow:auto"><table class="colorscripter-code-table" style="margin:0;padding:0;border:none;background-color:#fafafa;border-radius:4px;" cellspacing="0" cellpadding="0"><tr><td style="padding:6px;border-right:2px solid #e5e5e5"><div style="margin:0;padding:0;word-break:normal;text-align:right;color:#666;font-family:Consolas, 'Liberation Mono', Menlo, Courier, monospace !important;line-height:130%"><div style="line-height:130%">1</div><div style="line-height:130%">2</div><div style="line-height:130%">3</div><div style="line-height:130%">4</div><div style="line-height:130%">5</div><div style="line-height:130%">6</div><div style="line-height:130%">7</div><div style="line-height:130%">8</div><div style="line-height:130%">9</div><div style="line-height:130%">10</div><div style="line-height:130%">11</div><div style="line-height:130%">12</div><div style="line-height:130%">13</div><div style="line-height:130%">14</div><div style="line-height:130%">15</div><div style="line-height:130%">16</div><div style="line-height:130%">17</div><div style="line-height:130%">18</div><div style="line-height:130%">19</div></div></td><td style="padding:6px 0;text-align:left"><div style="margin:0;padding:0;color:#010101;font-family:Consolas, 'Liberation Mono', Menlo, Courier, monospace !important;line-height:130%"><div style="padding:0 6px; white-space:pre; line-height:130%">training_data&nbsp;=&nbsp;[</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;{</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'name':&nbsp;'김철수',</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'env_temperature':&nbsp;34,&nbsp;'env_humidity':&nbsp;80,&nbsp;'env_air_quality':&nbsp;120,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'body_temperature':&nbsp;37.2,&nbsp;'heart_rate':&nbsp;95,&nbsp;'oxygen_saturation':&nbsp;96,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'existing_asthma':&nbsp;1,&nbsp;'existing_diabetes':&nbsp;0,&nbsp;'existing_hypertension':&nbsp;0,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'existing_heart_disease':&nbsp;0,&nbsp;'existing_respiratory':&nbsp;0,&nbsp;'existing_skin_condition':&nbsp;0,&nbsp;'existing_allergy':&nbsp;1,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'age':&nbsp;23,&nbsp;'bmi':&nbsp;22.5,&nbsp;'stress_level':&nbsp;6,&nbsp;'sleep_hours':&nbsp;7,&nbsp;'exercise_intensity':&nbsp;3</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;},</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;{</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'name':&nbsp;'박영희',</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'env_temperature':&nbsp;28,&nbsp;'env_humidity':&nbsp;60,&nbsp;'env_air_quality':&nbsp;85,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'body_temperature':&nbsp;36.5,&nbsp;'heart_rate':&nbsp;78,&nbsp;'oxygen_saturation':&nbsp;98,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'existing_asthma':&nbsp;0,&nbsp;'existing_diabetes':&nbsp;1,&nbsp;'existing_hypertension':&nbsp;1,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'existing_heart_disease':&nbsp;0,&nbsp;'existing_respiratory':&nbsp;0,&nbsp;'existing_skin_condition':&nbsp;0,&nbsp;'existing_allergy':&nbsp;0,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;'age':&nbsp;25,&nbsp;'bmi':&nbsp;24.8,&nbsp;'stress_level':&nbsp;4,&nbsp;'sleep_hours':&nbsp;8,&nbsp;'exercise_intensity':&nbsp;2</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;}</div><div style="padding:0 6px; white-space:pre; line-height:130%">]</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;</div></div><div style="text-align:right;margin-top:-13px;margin-right:5px;font-size:9px;font-style:italic"><a href="http://colorscripter.com/info#e" target="_blank" style="color:#e5e5e5text-decoration:none">Colored by Color Scripter</a></div></td><td style="vertical-align:bottom;padding:0 2px 4px 0"><a href="http://colorscripter.com/info#e" target="_blank" style="text-decoration:none;color:white"><span style="font-size:9px;word-break:normal;background-color:#e5e5e5;color:white;border-radius:10px;padding:1px">cs</span></a></td></tr></table></div>

예측용 데이터 형식

<div class="colorscripter-code" style="color:#010101;font-family:Consolas, 'Liberation Mono', Menlo, Courier, monospace !important; position:relative !important;overflow:auto"><table class="colorscripter-code-table" style="margin:0;padding:0;border:none;background-color:#fafafa;border-radius:4px;" cellspacing="0" cellpadding="0"><tr><td style="padding:6px;border-right:2px solid #e5e5e5"><div style="margin:0;padding:0;word-break:normal;text-align:right;color:#666;font-family:Consolas, 'Liberation Mono', Menlo, Courier, monospace !important;line-height:130%"><div style="line-height:130%">1</div><div style="line-height:130%">2</div><div style="line-height:130%">3</div><div style="line-height:130%">4</div><div style="line-height:130%">5</div><div style="line-height:130%">6</div><div style="line-height:130%">7</div><div style="line-height:130%">8</div><div style="line-height:130%">9</div></div></td><td style="padding:6px 0;text-align:left"><div style="margin:0;padding:0;color:#010101;font-family:Consolas, 'Liberation Mono', Menlo, Courier, monospace !important;line-height:130%"><div style="padding:0 6px; white-space:pre; line-height:130%">new_soldier&nbsp;=&nbsp;{</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;'name':&nbsp;'이민수',</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;'env_temperature':&nbsp;36,&nbsp;'env_humidity':&nbsp;85,&nbsp;'env_air_quality':&nbsp;110,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;'body_temperature':&nbsp;38.1,&nbsp;'heart_rate':&nbsp;105,&nbsp;'oxygen_saturation':&nbsp;93,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;'existing_asthma':&nbsp;0,&nbsp;'existing_diabetes':&nbsp;1,&nbsp;'existing_hypertension':&nbsp;1,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;'existing_heart_disease':&nbsp;0,&nbsp;'existing_respiratory':&nbsp;0,&nbsp;'existing_skin_condition':&nbsp;0,&nbsp;'existing_allergy':&nbsp;0,</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;&nbsp;&nbsp;&nbsp;'age':&nbsp;24,&nbsp;'bmi':&nbsp;26.0,&nbsp;'stress_level':&nbsp;8,&nbsp;'sleep_hours':&nbsp;5,&nbsp;'exercise_intensity':&nbsp;4</div><div style="padding:0 6px; white-space:pre; line-height:130%">}</div><div style="padding:0 6px; white-space:pre; line-height:130%">&nbsp;</div></div><div style="text-align:right;margin-top:-13px;margin-right:5px;font-size:9px;font-style:italic"><a href="http://colorscripter.com/info#e" target="_blank" style="color:#e5e5e5text-decoration:none">Colored by Color Scripter</a></div></td><td style="vertical-align:bottom;padding:0 2px 4px 0"><a href="http://colorscripter.com/info#e" target="_blank" style="text-decoration:none;color:white"><span style="font-size:9px;word-break:normal;background-color:#e5e5e5;color:white;border-radius:10px;padding:1px">cs</span></a></td></tr></table></div>
