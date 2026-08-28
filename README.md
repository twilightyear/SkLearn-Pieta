### 1\. Overview

-   본 프로젝트는 군 복무 중 서로 다른 부대 동기들과 함께 **사이버 지식 정보방(사지방)** 환경에서 간단하게 만들어본 토이 팀 프로젝트다.
-   단어 **Pietà** 는 이탈리아어로 슬픔이나 비탄을 뜻하지만, 어원적 의미로는 **'자비를 베푸소서'** 의 의미를 지닌다.
-   프로젝트의 아이디어는 단순하다. 항시 군번줄을 착용하는 병사들에게 있어서, 소형 센서와 같은 모듈을 삽입한 후, 기존 의료 데이터들을 토대로 응급환자 발생을 사전에 차단 및 예방할 수 있는 효과를 가지는 군번줄을 구상해보자라는 목표 아래 프로젝트를 진행했다.


### 2\. Tech Stack

-   **Figma : Web Viewer** 를 제작하는데 사용했다.
-   **Scikit-Learn :** 데이터 분석을 통한 모델 제작에 사용했다.
-   **Pandas :** 데이터프레임 생성 및 데이터 분석 활용에 사용했다.
-   **Numpy : Pandas** 와 **Scikit-Learn** 의 기저 라이브러리로서 사용했다.

### 3\. Goal of this project

-   본 프로젝트를 진행한 환경상, 시도와 경험이라는 것에 의의를 두고 제한된 시간과 상황 속에서 프로젝트를 진행했다.
-   이 프로젝트를 진행하며 매우 제한된 상황 속에서의 기획 및 역할 분담. 그리고 주기적인 회의를 통한 프로젝트의 진행 그 자체가 잘 마무리 될 수 있을 수 있도록 하는 것이 목표였다.

### 4\. CI/CD

-   개발 환경상 **CI/CD** **파이프라인** 구축에 현실적인 어려움이 존재했다. 그렇기에 **Git Commit** 과 같은 작업은 전부 수동으로 처리했다.

---

## Logical Flow Design

-   아래와 같은 논리적 구조도를 따라 작동한다.
-   이를 통하여 위에서 언급했던 것 처럼 예기치 못한 응급환자 발생을 사전에 차단할 수 있을 것이다.

![제목을 입력해주세요_-001](https://github.com/user-attachments/assets/3800d28b-b7fa-4ad6-926e-beebb222d3c1)

## Physical Model Design

-   **Lora** 모듈, 바이탈 센서, **GPS** 모듈, 베터리를 최대한 **Compact** 하게 내장하여, 기존 군번줄 정도까지는 안되겠지만 적어도 최소한의 크기와 기능을 구현할 수 있는 모형 모델을 구상했다.

![제목을-입력해주세요_-001](https://github.com/user-attachments/assets/79ce7f3b-b3df-4e7c-aa77-e3b0074cd28d)

## Web Viewer Design

-   병사들이 각자 이러한 군번줄들을 가지고 있다면 관제할 수 있는 웹 뷰어가 있다면 관리에 용이할 것이다. 그렇기에 뷰어 또한 **Figma** 를 이용하여 **Layout** 을 제작해보았다.

![Container](https://github.com/user-attachments/assets/7da76fde-878a-4642-a481-999c1c38016e)

## System Initialization

**클래스 생성자(init)**

-   **self.model** : 학습된 머신러닝 모델을 저장할 변수, 초기값은 None
-   **self.feature\_columns** : 모델 입력에 사용할 17개 피처 컬럼명을 저장할 리스트, 초기값은 None
-   **self.target\_diseases** : 예측 대상인 8개 질병명을 저장하는 리스트
    -   **heat\_stroke, respiratory\_infection, cardiovascular\_stress, dehydration**
    -   **asthma\_attack, skin\_infection, pneumonia\_risk, diabetes\_complication**

### Data Pre-Processing

**prepare\_data() 함수 흐름**

-   **입력** : **soldier\_data** (딕셔너리 리스트 - 각 병사의 원시 데이터)
-   **출력** : **processed\_df** (전처리 완료된 **pandas DataFrame** )

**피처 컬럼**

**self.feature\_columns** 에 **17** 개 피처를 정의:

-   **환경 변수(3개)** : **env\_temperature, env\_humidity, env\_air\_quality**
-   **생체 정보(3개)** : **body\_temperature, heart\_rate, oxygen\_saturation**
-   **기존 질병(7개)** : **existing\_asthma, existing\_diabetes, existing\_hypertension, existing\_heart\_disease, existing\_respiratory, existing\_skin\_condition, existing\_allergy**
-   **추가 요소(4개)** : **age, bmi, stress\_level, sleep\_hours, exercise\_intensity**

**결측치 처리( handle\_missing\_values )**

-   **numeric\_cols**: 수치형 변수 리스트 (체온, 심박수, 산소포화도, 나이, BMI)
-   **binary\_cols**: 바이너리 변수 리스트 (existing\_로 시작하는 모든 질병 컬럼)
-   수치형은 중앙값으로, 바이너리는 0으로 결측치 채움

**이상치 처리( handle\_outliers )**

-   **outlier\_ranges** : 각 생체정보의 허용 범위를 정의한 딕셔너리
    -   체온 : **35.0~42.0℃** , 심박수: **40~200bpm** , 산소포화도: **70~100%**
-   **clip** 함수로 범위를 벗어나는 값을 경계값으로 조정

**피처 스케일링( feature\_scaling )**

-   현재는 원본 데이터를 그대로 반환 (랜덤포레스트는 스케일에 민감하지 않음)

## 위험도 규칙 생성

**create\_risk\_rules() 함수 흐름**

-   **입력** : **df** (전처리된 **DataFrame** )
-   **출력** : **risk\_labels** ( **numpy array** , **shape** : 병사 수 × 8개 질병)

**반복문 구조**

-   **risk\_labels** : 모든 병사의 위험도를 저장할 빈 리스트
-   **diseases\_risk** : 각 병사별 **8** 개 질병의 위험도를 저장하는 리스트 ( **0** 으로 초기화)

**각 질병별 위험도 계산 로직**

-   **열사병** (고온 + 고습) 또는 고체온 조건 확인
-   **호흡기감염** : 기존 호흡기 질환 + (고습 또는 저산소포화도)
-   **심혈관스트레스** : 기존 심혈관 질환 + (빈맥 또는 서맥)
-   **탈수** : (고온 + 저습) + 빈맥
-   **천식발작** : 기존 천식 + (나쁜 공기질 또는 저산소포화도)
-   **피부감염** : 기존 피부질환 + (고습 + 고온)
-   **폐렴위험** : 기존 호흡기 질환 + (고체온 + 저산소포화도)
-   **당뇨합병증** : 기존 당뇨 + (고스트레스 또는 수면부족)

**추가 위험 조건**

-   **극심한 저산소증** **(90% 미만)** : 호흡기감염, 폐렴위험 자동 위험 설정
-   **고열** **(38.5℃ 초과)** : 열사병, 호흡기감염 자동 위험 설정

## 모델 학습

**train\_model()**

-   **입력** : **soldier\_data** (학습용 병사 데이터)

**데이터 준비**

-   **processed\_df** : **prepare\_data()** 로 전처리된 **DataFrame**
-   **X** : **feature\_columns** 에 해당하는 피처만 선택한 입력 데이터
-   **y** : **create\_risk\_rules()** 로 생성한 위험도 레이블

**모델 정의**

-   **base\_classifier** : **RandomForestClassifier** 객체
    -   **n\_estimators=100** : **100** 개의 결정트리
    -   **max\_depth=10** : 최대 깊이 **10** (과적합 방지)
    -   **random\_state=42** : 재현성을 위한 시드 고정
-   **self.model** : **MultiOutputClassifier** 로 감싼 다중 출력 분류기

**학습 실행**

-   **fit()** 메서드로 **X** 와 **y** 를 사용하여 모델 학습
-   각 질병별로 독립적인 분류기가 동시에 학습됨

## 예측 수행 단계

**predict\_diseases()**

-   **입력** : **new\_soldier\_data** (새 병사의 딕셔너리 데이터)
-   **출력** : **result** (예측 결과를 담은 딕셔너리)

**사전 검사**

-   **self.model** 이 **None** 인지 확인 (학습 여부 검사)

**입력 데이터 처리**

-   **input\_df** : **prepare\_data()** 로 전처리된 **DataFrame**
-   **X\_new** : **feature\_columns** 에 해당하는 피처 데이터

**예측 실행**

-   **predictions** : **predict()** 로 얻은 **0/1** 이진 예측값 ( **8개** 질병)
-   **prediction\_probs** : **predict\_proba()** 로 얻은 각 질병별 확률값

**결과 구조화**

-   **soldier\_id** : 병사 이름
-   **result** : 결과를 담을 딕셔너리
-   **vital\_signs** : 3가지 생체정보 (체온, 심박수, 산소포화도)
-   **predicted\_risks** : 상세 위험도 정보 리스트
-   **high\_risk\_diseases** : 고위험 질병명 리스트
-   **recommendations** : 권장사항 리스트

**위험 질병 처리**

-   **predictions** 에서 **1** 로 예측된 질병들만 처리
-   각 질병의 확률값을 계산하여 **predicted\_risks** 에 추가
-   질병명을 **high\_risk\_diseases** 에 추가

## 권장사항 생성 단계

**generate\_recommendations() 함수 흐름**

-   **입력** : **high\_risk\_diseases** (고위험 질병 리스트), **vital\_signs** (생체정보 딕셔너리)
-   **출력** : **recommendations** (권장사항 리스트)

**생체정보 기반 권장사항**

-   **체온 검사** **38℃** 초과 시 고열 경고, **36℃** 미만 시 저체온 경고
-   **심박수 검사** : **100bpm** 초과 시 빈맥 경고, **60bpm** 미만 시 서맥 경고
-   **산소포화도 검사** : **90%** 미만 시 심각한 경고, **95%** 미만 시 주의 경고

**질병별 권장사항**

-   **disease\_recommendations**: 각 질병에 대한 구체적 대응 방안을 담은 딕셔너리
-   **high\_risk\_diseases** 리스트의 각 질병에 대해 해당 권장사항을 추가

**기본 메시지**

-   권장사항이 없으면 **"정상"** 메시지 제공

## 전체 실행 흐름 (example\_usage)

**초기화**

-   **predictor** **MilitaryDiseasePredictor** 객체 생성

**샘플 데이터 준비**

-   **sample\_data** : 학습용 병사 데이터 리스트 (딕셔너리들의 리스트)

**모델 학습**

-   **train\_model(sample\_data)** 호출하여 전체 학습 파이프라인 실행

**새 병사 예측**

-   **new\_soldier**: 예측 대상 병사의 데이터 (딕셔너리)
-   **result**: **predict\_diseases(new\_soldier)** 호출하여 예측 결과 획득

**결과 출력**

-   **result** 딕셔너리의 각 요소를 형식에 맞춰 콘솔에 출력

## 핵심 데이터 흐름 요약

> 원시 데이터 → DataFrame 변환 → 피처 선택 → 결측치/이상치 처리 → 위험도 규칙 적용 → 모델 학습 →  
> 새 데이터 입력 → 전처리 → 예측 → 결과 해석 → 권장사항 생성 → 최종 출력

**학습용 데이터 형식 ( Test Data )**

|   1  2  3  4  5  6  7  8  9  10  11  12  13  14  15  16  17  18  19     |   training\_data = \[      {          'name': '김철수',          'env\_temperature': 34, 'env\_humidity': 80, 'env\_air\_quality': 120,          'body\_temperature': 37.2, 'heart\_rate': 95, 'oxygen\_saturation': 96,          'existing\_asthma': 1, 'existing\_diabetes': 0, 'existing\_hypertension': 0,          'existing\_heart\_disease': 0, 'existing\_respiratory': 0, 'existing\_skin\_condition': 0, 'existing\_allergy': 1,          'age': 23, 'bmi': 22.5, 'stress\_level': 6, 'sleep\_hours': 7, 'exercise\_intensity': 3      },      {          'name': '박영희',          'env\_temperature': 28, 'env\_humidity': 60, 'env\_air\_quality': 85,          'body\_temperature': 36.5, 'heart\_rate': 78, 'oxygen\_saturation': 98,          'existing\_asthma': 0, 'existing\_diabetes': 1, 'existing\_hypertension': 1,          'existing\_heart\_disease': 0, 'existing\_respiratory': 0, 'existing\_skin\_condition': 0, 'existing\_allergy': 0,          'age': 25, 'bmi': 24.8, 'stress\_level': 4, 'sleep\_hours': 8, 'exercise\_intensity': 2      }  \]  [Colored by Color Scripter](http://colorscripter.com/info#e)   | [cs](http://colorscripter.com/info#e) |
| --- | --- | --- |

**예측용 데이터 형식 ( Validation Data )**

|   1  2  3  4  5  6  7  8  9     |   new\_soldier = {      'name': '이민수',      'env\_temperature': 36, 'env\_humidity': 85, 'env\_air\_quality': 110,      'body\_temperature': 38.1, 'heart\_rate': 105, 'oxygen\_saturation': 93,      'existing\_asthma': 0, 'existing\_diabetes': 1, 'existing\_hypertension': 1,      'existing\_heart\_disease': 0, 'existing\_respiratory': 0, 'existing\_skin\_condition': 0, 'existing\_allergy': 0,      'age': 24, 'bmi': 26.0, 'stress\_level': 8, 'sleep\_hours': 5, 'exercise\_intensity': 4  }  [Colored by Color Scripter](http://colorscripter.com/info#e)   | [cs](http://colorscripter.com/info#e) |
| --- | --- | --- |
