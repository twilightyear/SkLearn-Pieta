import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, hamming_loss
import warnings
warnings.filterwarnings('ignore')

class MilitaryDiseasePredictor:
    """
    =====================================================================================
    군 병사 질병 예측 AI 모델 클래스
    =====================================================================================
    
    목적: 환경변수, 개인 생체정보(체온, 심박수, 혈중산소포화도), 기존 질병 정보를 
          종합하여 병사가 주의해야 할 질병을 예측하는 다중 레이블 분류 모델
    
    주요 기능:
    1. 데이터 전처리 (결측치, 이상치 처리)
    2. 규칙 기반 위험도 레이블 생성
    3. 다중 출력 랜덤포레스트 모델 학습
    4. 신규 병사 질병 위험도 예측
    5. 예측 결과 기반 권장사항 제공
    
    사용 모델: MultiOutputClassifier + RandomForestClassifier
    - 다중 레이블 분류: 한 병사가 여러 질병 위험을 동시에 가질 수 있음
    - 랜덤포레스트: 강건하고 해석 가능한 앙상블 모델
    """
    
    def __init__(self):
        """
        클래스 초기화 함수
        모델과 주요 변수들을 초기 설정
        """
        # 학습된 모델을 저장할 변수 (초기에는 None)
        self.model = None
        
        # 모델 입력에 사용할 피처 컬럼명들을 저장할 변수
        self.feature_columns = None
        
        # 예측 대상이 되는 8가지 주요 질병 정의
        # 각 질병은 군 환경에서 자주 발생하거나 주의가 필요한 질병들
        self.target_diseases = [
            'heat_stroke',           # 열사병 - 고온 환경에서 발생
            'respiratory_infection', # 호흡기감염 - 집단생활로 인한 감염 위험
            'cardiovascular_stress', # 심혈관계스트레스 - 과도한 훈련, 스트레스
            'dehydration',          # 탈수 - 충분하지 않은 수분 섭취
            'asthma_attack',        # 천식발작 - 기존 천식 환자의 악화
            'skin_infection',       # 피부감염 - 습한 환경, 위생 문제
            'pneumonia_risk',       # 폐렴위험 - 호흡기 질환의 심화
            'diabetes_complication' # 당뇨합병증 - 기존 당뇨 환자의 관리 문제
        ]
        
    def prepare_data(self, soldier_data):
        """
        ==================================================================================
        데이터 전처리 함수
        ==================================================================================
        
        목적: 병원에서 제공받은 원시 데이터를 머신러닝 모델이 사용할 수 있는 
              정제된 형태로 변환
        
        처리 과정:
        1. 리스트형 데이터를 pandas DataFrame으로 변환
        2. 필요한 피처 컬럼 정의
        3. 결측치 처리 (중앙값, 0값 대체)
        4. 이상치 처리 (정상 범위로 클리핑)
        5. 피처 스케일링 (필요시)
        
        Parameters:
        soldier_data: 병사들의 원시 데이터 (딕셔너리 리스트 형태)
        
        Returns:
        processed_df: 전처리가 완료된 pandas DataFrame
        """
        
        # 딕셔너리 리스트를 pandas DataFrame으로 변환
        # 이렇게 하면 행렬 형태의 데이터로 쉽게 조작 가능
        df = pd.DataFrame(soldier_data)
        
        # 모델 입력에 사용할 피처(특성) 컬럼들을 정의
        # 총 17개 피처: 환경변수(3) + 생체정보(3) + 기존질병(7) + 추가요소(4)
        self.feature_columns = [
            # === 환경 변수 (3개) ===
            # 모든 병사가 공유하는 외부 환경 조건
            'env_temperature',    # 환경 온도 (℃) - 열사병, 탈수 위험과 직결
            'env_humidity',       # 환경 습도 (%) - 호흡기, 피부 질환과 관련
            'env_air_quality',    # 공기질 지수 - 호흡기 질환, 천식 악화 요인
            
            # === 개인 생체 정보 (3개) ===
            # 각 병사의 현재 건강 상태를 나타내는 핵심 지표
            'body_temperature',   # 체온 (℃) - 감염, 열사병의 가장 직접적 지표
            'heart_rate',         # 심박수 (bpm) - 심혈관계, 탈수, 스트레스 지표
            'oxygen_saturation',  # 혈중 산소포화도 (%) - 호흡기 기능의 핵심 지표
            
            # === 기존 질병 정보 (7개) ===
            # 각 병사가 가지고 있는 기저 질환 (0: 없음, 1: 있음)
            'existing_asthma',         # 천식 - 호흡기 관련 질병 위험 증가
            'existing_diabetes',       # 당뇨 - 면역력 저하, 합병증 위험
            'existing_hypertension',   # 고혈압 - 심혈관계 위험 증가
            'existing_heart_disease',  # 심장질환 - 심혈관계 스트레스 위험
            'existing_respiratory',    # 호흡기질환 - 폐렴, 감염 위험 증가
            'existing_skin_condition', # 피부질환 - 피부 감염 위험 증가
            'existing_allergy',        # 알레르기 - 환경 변화에 대한 민감도 증가
            
            # === 추가 위험 요소 (4개) ===
            # 질병 발생에 영향을 미치는 개인적 요인들
            'age',                # 나이 - 면역력, 회복력과 관련
            'bmi',                # 체질량지수 - 비만도, 전반적 건강 상태
            'stress_level',       # 스트레스 수준 (1-10 척도) - 면역력 저하 요인
            'sleep_hours',        # 수면시간 - 면역력, 회복력과 직결
            'exercise_intensity'  # 운동강도 (1-5 척도) - 과도한 운동은 위험 요인
        ]
        
        # 단계적 데이터 전처리 수행
        df = self._handle_missing_values(df)  # 1단계: 결측치 처리
        df = self._handle_outliers(df)        # 2단계: 이상치 처리
        df = self._feature_scaling(df)        # 3단계: 피처 스케일링
        
        return df
    
    def _handle_missing_values(self, df):
        """
        ==================================================================================
        결측치 처리 함수
        ==================================================================================
        
        목적: 데이터에서 누락된 값들을 적절한 방법으로 채워넣음
        
        처리 방법:
        1. 수치형 변수: 중앙값(median)으로 대체 - 이상치에 덜 민감
        2. 바이너리 변수: 0으로 대체 - 질병이 없다고 가정하는 것이 안전
        
        Parameters:
        df: 결측치가 포함된 데이터프레임
        
        Returns:
        df: 결측치가 처리된 데이터프레임
        """
        
        # 수치형 변수들을 정의 (생체정보 3개 + 기본 정보)
        # 이들은 연속된 수치 값을 가지므로 중앙값으로 대체
        numeric_cols = ['body_temperature', 'heart_rate', 'oxygen_saturation', 'age', 'bmi']
        
        for col in numeric_cols:
            if col in df.columns:
                # 해당 컬럼의 중앙값으로 결측치 채움
                # 중앙값을 사용하는 이유: 평균보다 이상치에 덜 민감함
                df[col] = df[col].fillna(df[col].median())
        
        # 바이너리 변수들 (기존 질병 정보)을 정의
        # 'existing_'로 시작하는 모든 컬럼을 찾아 처리
        binary_cols = [col for col in df.columns if col.startswith('existing_')]
        for col in binary_cols:
            if col in df.columns:
                # 질병 정보가 없으면 '질병이 없다(0)'고 가정
                # 이는 의료적으로 보수적인 접근 방식
                df[col] = df[col].fillna(0)
                
        return df
    
    def _handle_outliers(self, df):
        """
        ==================================================================================
        이상치 처리 함수
        ==================================================================================
        
        목적: 의학적으로 불가능하거나 비현실적인 값들을 정상 범위로 조정
        
        처리 방법: 클리핑(Clipping) - 최솟값과 최댓값을 지정하여 범위 제한
        
        각 생체정보별 정상 범위:
        - 체온: 35.0-42.0℃ (생존 가능한 체온 범위)
        - 심박수: 40-200bpm (극한 상황 포함한 가능 범위)
        - 산소포화도: 70-100% (측정 가능한 범위)
        
        Parameters:
        df: 이상치가 포함된 데이터프레임
        
        Returns:
        df: 이상치가 처리된 데이터프레임
        """
        
        # 각 생체정보별 허용 가능한 최솟값과 최댓값 정의
        outlier_ranges = {
            'body_temperature': (35.0, 42.0),    # 체온 범위 (℃)
            # 35℃ 미만: 저체온증, 42℃ 초과: 생명 위험
            
            'heart_rate': (40, 200),             # 심박수 범위 (bpm)  
            # 40 미만: 심각한 서맥, 200 초과: 극심한 빈맥
            
            'oxygen_saturation': (70, 100)       # 혈중 산소포화도 범위 (%)
            # 70% 미만: 측정 오류 가능성, 100% 초과: 물리적 불가능
        }
        
        # 각 컬럼에 대해 범위 제한 적용
        for col, (min_val, max_val) in outlier_ranges.items():
            if col in df.columns:
                # clip 함수: 지정한 범위를 벗어나는 값들을 경계값으로 조정
                # 예: 체온이 45℃이면 42℃로, 30℃이면 35℃로 조정
                df[col] = df[col].clip(lower=min_val, upper=max_val)
        
        return df
    
    def _feature_scaling(self, df):
        """
        ==================================================================================
        피처 스케일링 함수
        ==================================================================================
        
        목적: 서로 다른 스케일을 가진 변수들을 정규화
        
        현재 구현: 스케일링 없이 원본 값 사용
        - 랜덤포레스트는 스케일에 민감하지 않은 모델이므로 생략
        - 필요시 StandardScaler, MinMaxScaler 등을 적용할 수 있음
        
        Parameters:
        df: 스케일링 대상 데이터프레임
        
        Returns:
        df: 스케일링 처리된 데이터프레임 (현재는 원본 그대로)
        """
        
        # 현재는 원본 데이터를 그대로 반환
        # 향후 필요시 아래와 같은 코드로 스케일링 적용 가능:
        # from sklearn.preprocessing import StandardScaler
        # scaler = StandardScaler()
        # df[numeric_columns] = scaler.fit_transform(df[numeric_columns])
        
        return df
    
    def create_risk_rules(self, df):
        """
        ==================================================================================
        질병 위험도 규칙 생성 함수
        ==================================================================================
        
        목적: 의학적 지식과 경험을 바탕으로 각 병사의 질병별 위험도를 계산
        
        작동 원리:
        1. 각 질병별로 위험 요인들을 정의
        2. 환경변수 + 생체정보 + 기존질병을 조합하여 위험도 판단
        3. 조건을 만족하면 해당 질병 위험도를 1로 설정
        
        이는 '규칙 기반 전문가 시스템'의 접근 방식으로,
        실제 의료진의 판단 과정을 코드로 구현한 것
        
        Parameters:
        df: 전처리된 병사 데이터
        
        Returns:
        risk_labels: 각 병사별 8개 질병의 위험도 배열 (numpy array)
                    shape: (병사 수, 8) - 각 원소는 0(안전) 또는 1(위험)
        """
        
        risk_labels = []  # 모든 병사의 위험도를 저장할 리스트
        
        # 각 병사별로 위험도 계산
        for idx, row in df.iterrows():
            # 8개 질병의 위험도를 0으로 초기화
            diseases_risk = [0] * len(self.target_diseases)
            
            # === 1. 열사병(Heat Stroke) 위험도 계산 ===
            # 위험 조건: (고온 + 고습) 또는 고체온
            if (row['env_temperature'] > 30 and row['env_humidity'] > 70) or row['body_temperature'] > 37.5:
                diseases_risk[0] = 1  # heat_stroke 위험
                # 의학적 근거: 체온조절 실패로 인한 열사병 발생
            
            # === 2. 호흡기감염(Respiratory Infection) 위험도 계산 ===
            # 위험 조건: 기존 호흡기 질환 + (고습 또는 저산소포화도)
            if row['existing_asthma'] == 1 or row['existing_respiratory'] == 1:
                if row['env_humidity'] > 80 or row['oxygen_saturation'] < 95:
                    diseases_risk[1] = 1  # respiratory_infection 위험
                    # 의학적 근거: 기존 호흡기 환자는 감염에 취약
            
            # === 3. 심혈관계 스트레스(Cardiovascular Stress) 위험도 계산 ===
            # 위험 조건: 기존 심혈관 질환 + (빈맥 또는 서맥)
            if row['existing_heart_disease'] == 1 or row['existing_hypertension'] == 1:
                if row['heart_rate'] > 100 or row['heart_rate'] < 50:
                    diseases_risk[2] = 1  # cardiovascular_stress 위험
                    # 의학적 근거: 심박수 이상은 심혈관계 부담 증가
            
            # === 4. 탈수(Dehydration) 위험도 계산 ===
            # 위험 조건: (고온 + 저습) + 빈맥
            if row['env_temperature'] > 32 and row['env_humidity'] < 30:
                if row['heart_rate'] > 90:  # 탈수시 심박수 증가하는 생리적 반응
                    diseases_risk[3] = 1  # dehydration 위험
                    # 의학적 근거: 수분 손실로 인한 순환 혈량 감소
            
            # === 5. 천식발작(Asthma Attack) 위험도 계산 ===
            # 위험 조건: 기존 천식 + (나쁜 공기질 또는 저산소포화도)
            if row['existing_asthma'] == 1:
                if row['env_air_quality'] > 100 or row['oxygen_saturation'] < 92:
                    diseases_risk[4] = 1  # asthma_attack 위험
                    # 의학적 근거: 공기질 악화는 천식 악화 요인
            
            # === 6. 피부감염(Skin Infection) 위험도 계산 ===
            # 위험 조건: 기존 피부질환 + (고습 + 고온)
            if row['existing_skin_condition'] == 1:
                if row['env_humidity'] > 75 and row['env_temperature'] > 28:
                    diseases_risk[5] = 1  # skin_infection 위험
                    # 의학적 근거: 고온다습한 환경은 세균 번식 촉진
            
            # === 7. 폐렴위험(Pneumonia Risk) 계산 ===
            # 위험 조건: 기존 호흡기 질환 + (고체온 + 저산소포화도)
            if row['existing_respiratory'] == 1:
                if row['body_temperature'] > 37.5 and row['oxygen_saturation'] < 94:
                    diseases_risk[6] = 1  # pneumonia_risk 위험
                    # 의학적 근거: 발열 + 저산소증은 폐렴의 전형적 증상
            
            # === 8. 당뇨합병증(Diabetes Complication) 위험도 계산 ===
            # 위험 조건: 기존 당뇨 + (고스트레스 또는 수면부족)
            if row['existing_diabetes'] == 1:
                if row['stress_level'] > 6 or row['sleep_hours'] < 6:
                    diseases_risk[7] = 1  # diabetes_complication 위험
                    # 의학적 근거: 스트레스와 수면부족은 혈당 조절 악화
            
            # === 추가 위험 조건: 심각한 생체 이상 시 ===
            # 극심한 저산소증: 호흡기 관련 질병 위험 증가
            if row['oxygen_saturation'] < 90:  # 심각한 저산소증
                diseases_risk[1] = 1  # 호흡기감염 위험
                diseases_risk[6] = 1  # 폐렴위험
                # 의학적 근거: 저산소증은 호흡기 응급상황
            
            # 고열: 감염성 질병 위험 증가
            if row['body_temperature'] > 38.5:  # 고열
                diseases_risk[0] = 1  # 열사병 위험
                diseases_risk[1] = 1  # 호흡기감염 위험
                # 의학적 근거: 고열은 중증 감염의 징후
            
            # 계산된 위험도를 리스트에 추가
            risk_labels.append(diseases_risk)
        
        # 리스트를 numpy 배열로 변환하여 반환
        # shape: (병사 수, 8개 질병)
        return np.array(risk_labels)
    
    def train_model(self, soldier_data):
        """
        ==================================================================================
        모델 학습 함수
        ==================================================================================
        
        목적: 병사 데이터를 사용하여 질병 예측 모델을 학습
        
        학습 과정:
        1. 데이터 전처리 수행
        2. 입력 피처(X)와 타겟 레이블(y) 준비
        3. 다중 출력 랜덤포레스트 모델 정의
        4. 모델 학습 실행
        
        사용 모델: MultiOutputClassifier + RandomForestClassifier
        - MultiOutputClassifier: 다중 레이블 분류를 위한 래퍼
        - RandomForestClassifier: 각 질병별 독립적인 분류기
        
        Parameters:
        soldier_data: 학습용 병사 데이터 (딕셔너리 리스트)
        """
        
        print("데이터 전처리를 시작합니다...")
        # 1단계: 원시 데이터를 모델 입력용으로 전처리
        processed_df = self.prepare_data(soldier_data)
        
        print("피처 데이터를 준비합니다...")
        # 2단계: 입력 피처(X) 준비
        # self.feature_columns에 정의된 17개 피처만 선택
        X = processed_df[self.feature_columns]
        
        print("타겟 레이블을 생성합니다...")
        # 3단계: 타겟 레이블(y) 생성
        # 규칙 기반으로 각 병사의 질병별 위험도 계산
        y = self.create_risk_rules(processed_df)
        
        print("모델을 정의합니다...")
        # 4단계: 다중 출력 분류 모델 정의
        
        # 기본 분류기: 랜덤포레스트
        # n_estimators=100: 100개의 결정트리 사용
        # max_depth=10: 각 트리의 최대 깊이 제한 (과적합 방지)
        # random_state=42: 재현 가능한 결과를 위한 시드 고정
        base_classifier = RandomForestClassifier(
            n_estimators=100,    # 트리 개수: 많을수록 성능 향상, 계산 시간 증가
            max_depth=10,        # 트리 깊이: 깊을수록 복잡한 패턴 학습, 과적합 위험
            random_state=42      # 랜덤 시드: 동일한 결과 재현을 위해 설정
        )
        
        # 다중 출력 분류기로 감싸기
        # 8개 질병에 대해 독립적인 분류기를 동시에 학습
        self.model = MultiOutputClassifier(base_classifier)
        
        print("모델 학습을 시작합니다...")
        # 5단계: 모델 학습 실행
        # X: (병사 수, 17개 피처), y: (병사 수, 8개 질병)
        self.model.fit(X, y)
        
        # 학습 완료 메시지 출력
        print("=" * 50)
        print("모델 학습이 완료되었습니다!")
        print(f"학습 데이터 크기: {X.shape[0]}명의 병사")
        print(f"사용된 피처 수: {len(self.feature_columns)}개")
        print("생체 정보: 체온, 심박수, 혈중산소포화도")
        print(f"예측 대상 질병 수: {len(self.target_diseases)}개")
        print("=" * 50)
    
    def predict_diseases(self, new_soldier_data):
        """
        ==================================================================================
        질병 위험도 예측 함수
        ==================================================================================
        
        목적: 새로운 병사의 데이터를 입력받아 질병 위험도를 예측
        
        예측 과정:
        1. 모델 학습 여부 확인
        2. 입력 데이터 전처리
        3. 모델을 사용한 예측 수행
        4. 예측 결과 해석 및 포맷팅
        5. 권장사항 생성
        
        Parameters:
        new_soldier_data: 새 병사의 데이터 (딕셔너리)
        
        Returns:
        result: 예측 결과와 권장사항을 포함한 딕셔너리
        """
        
        # 모델 학습 여부 확인
        if self.model is None:
            raise ValueError("모델이 학습되지 않았습니다. train_model()을 먼저 실행하세요.")
        
        # 1단계: 입력 데이터를 리스트 형태로 변환하여 전처리 함수에 전달
        input_df = self.prepare_data([new_soldier_data])
        
        # 2단계: 모델 입력용 피처 준비
        X_new = input_df[self.feature_columns]
        
        # 3단계: 예측 수행
        # predict: 0 또는 1의 이진 예측값
        # predict_proba: 각 클래스(0, 1)에 대한 확률값
        predictions = self.model.predict(X_new)[0]  # [0]: 첫 번째(유일한) 병사의 결과
        prediction_probs = self.model.predict_proba(X_new)  # 각 질병별 확률
        
        # 4단계: 결과 구조화
        result = {
            'soldier_id': new_soldier_data.get('name', 'Unknown'),  # 병사 이름
            'vital_signs': {  # 핵심 생체정보
                'body_temperature': new_soldier_data.get('body_temperature'),
                'heart_rate': new_soldier_data.get('heart_rate'),
                'oxygen_saturation': new_soldier_data.get('oxygen_saturation')
            },
            'predicted_risks': [],      # 상세 위험도 정보
            'high_risk_diseases': [],   # 고위험 질병 목록
            'recommendations': []       # 권장사항
        }
        
        # 5단계: 각 질병별 예측 결과 처리
        for i, (disease, risk) in enumerate(zip(self.target_diseases, predictions)):
            if risk == 1:  # 위험한 것으로 예측된 질병만 처리
                # 확률 계산 (다중 분류기의 경우 각 질병별로 확률이 다름)
                # prediction_probs[i][0]: i번째 질병의 첫 번째 병사에 대한 확률
                # [1]: 위험(1) 클래스의 확률
                prob = prediction_probs[i][0][1] if len(prediction_probs[i][0]) > 1 else 0.5
                
                # 위험도 정보 추가
                result['predicted_risks'].append({
                    'disease': disease,
                    'risk_level': 'HIGH',
                    'probability': prob
                })
                result['high_risk_diseases'].append(disease)
        
        # 6단계: 권장사항 생성
        result['recommendations'] = self._generate_recommendations(
            result['high_risk_diseases'], 
            result['vital_signs']
        )
        
        return result
    
    def _generate_recommendations(self, high_risk_diseases, vital_signs):
        """
        ==================================================================================
        권장사항 생성 함수
        ==================================================================================
        
        목적: 예측된 위험 질병과 생체정보를 바탕으로 구체적인 대응 방안 제시
        
        권장사항 종류:
        1. 생체정보 기반 즉시 대응 방안
        2. 질병별 예방 및 관리 방안
        
        Parameters:
        high_risk_diseases: 고위험으로 예측된 질병 목록
        vital_signs: 병사의 현재 생체정보
        
        Returns:
        recommendations: 권장사항 리스트
        """
        
        recommendations = []
        
        # === 생체정보 기반 즉시 대응 권장사항 ===
        
        # 체온 이상 시 권장사항
        if vital_signs['body_temperature'] > 38.0:
            recommendations.append("WARNING - 고열 감지: 즉시 해열 조치, 충분한 수분 섭취, 의료진 상담 필요")
        elif vital_signs['body_temperature'] < 36.0:
            recommendations.append("WARNING - 저체온 감지: 보온 조치, 따뜻한 음료 섭취, 체온 모니터링 필요")
        
        # 심박수 이상 시 권장사항
        if vital_signs['heart_rate'] > 100:
            recommendations.append("WARNING - 빈맥 감지: 과도한 활동 제한, 안정을 취하고 지속적 모니터링 필요")
        elif vital_signs['heart_rate'] < 60:
            recommendations.append("WARNING - 서맥 감지: 지속적인 심박수 모니터링, 의료진 상담 필요")
        
        # 산소포화도 이상 시 권장사항 (가장 중요!)
        if vital_signs['oxygen_saturation'] < 90:
            recommendations.append("CRITICAL - 심각한 산소포화도 저하: 즉시 응급처치 필요, 긴급 후송 요망")
        elif vital_signs['oxygen_saturation'] < 95:
            recommendations.append("WARNING - 산소포화도 저하: 즉시 의료진 상담, 산소공급 검토 필요")
        
        # === 질병별 구체적 권장사항 ===
        # 각 질병에 대한 전문적인 대응 방안 제시
        disease_recommendations = {
            'heat_stroke': 'HEAT STROKE 위험: 시원한 곳 이동, 체온 낮추기, 전해질 보충, 젖은 수건 적용',
            'respiratory_infection': 'RESPIRATORY INFECTION 위험: 마스크 착용, 환기 확보, 기침 예절, 충분한 휴식',
            'cardiovascular_stress': 'CARDIOVASCULAR STRESS: 안정, 심박수 지속 모니터링, 즉시 의료진 상담',
            'dehydration': 'DEHYDRATION 위험: 지속적 수분 섭취, 전해질 보충, 시원한 환경 유지',
            'asthma_attack': 'ASTHMA ATTACK 위험: 흡입기 준비, 유발요인 회피, 산소포화도 모니터링',
            'skin_infection': 'SKIN INFECTION 위험: 철저한 청결 유지, 건조한 환경, 상처 부위 관리',
            'pneumonia_risk': 'PNEUMONIA 위험: 즉시 의료진 상담, 산소포화도 지속 모니터링, 충분한 휴식',
            'diabetes_complication': 'DIABETES COMPLICATION 위험: 혈당 수치 모니터링, 규칙적 식사, 스트레스 관리'
        }
        
        # 예측된 고위험 질병에 대한 권장사항 추가
        for disease in high_risk_diseases:
            if disease in disease_recommendations:
                recommendations.append(disease_recommendations[disease])
        
        # 권장사항이 없는 경우 기본 메시지 제공
        if not recommendations:
            recommendations.append("NORMAL - 현재 특별한 위험 요소가 감지되지 않았습니다. 지속적인 건강 관리를 유지하세요.")
        
        return recommendations

# ========================================================================================
# 사용 예시 및 테스트 코드
# ========================================================================================

def example_usage():
    """
    ==================================================================================
    코드 사용 예시 및 테스트 함수
    ==================================================================================
    
    실제 사용 시나리오를 보여주는 예제 코드
    1. 모델 초기화
    2. 샘플 데이터로 모델 학습
    3. 새로운 병사 데이터로 예측 수행
    4. 결과 해석 및 출력
    """
    
    print("군 병사 질병 예측 AI 시스템을 시작합니다.")
    print("=" * 60)
    
    # 1단계: AI 모델 초기화
    predictor = MilitaryDiseasePredictor()
    
    # 2단계: 학습용 샘플 데이터 준비
    # 실제 환경에서는 병원에서 제공받은 대량의 실제 데이터 사용
    sample_data = [
        {
            'name': '김병사',
            'env_temperature': 34,        # 고온 환경
            'env_humidity': 80,           # 고습 환경
            'env_air_quality': 120,       # 나쁜 공기질
            'body_temperature': 37.8,     # 미열
            'heart_rate': 95,             # 정상 범위 상한
            'oxygen_saturation': 96,      # 정상
            'existing_asthma': 1,         # 천식 보유
            'existing_diabetes': 0,
            'existing_hypertension': 0,
            'existing_heart_disease': 0,
            'existing_respiratory': 0,
            'existing_skin_condition': 0,
            'existing_allergy': 1,        # 알레르기 보유
            'age': 22,
            'bmi': 23.5,                  # 정상 체중
            'stress_level': 6,            # 중간 스트레스
            'sleep_hours': 7,             # 충분한 수면
            'exercise_intensity': 3       # 중간 강도 운동
        },
        # 추가 샘플 데이터 (실제로는 수백~수천 명의 데이터 필요)
        {
            'name': '이병사',
            'env_temperature': 28,
            'env_humidity': 60,
            'env_air_quality': 80,
            'body_temperature': 36.5,
            'heart_rate': 75,
            'oxygen_saturation': 98,
            'existing_asthma': 0,
            'existing_diabetes': 1,       # 당뇨 보유
            'existing_hypertension': 0,
            'existing_heart_disease': 0,
            'existing_respiratory': 0,
            'existing_skin_condition': 1, # 피부질환 보유
            'existing_allergy': 0,
            'age': 25,
            'bmi': 26.2,
            'stress_level': 4,
            'sleep_hours': 8,
            'exercise_intensity': 2
        }
        # ... 실제로는 더 많은 데이터 필요
    ]
    
    # 3단계: 모델 학습
    predictor.train_model(sample_data)
    
    # 4단계: 새로운 병사에 대한 예측 수행
    print("\n새로운 병사의 질병 위험도를 예측합니다...")
    
    new_soldier = {
        'name': '박병사',
        'env_temperature': 36,           # 매우 고온
        'env_humidity': 85,              # 매우 고습
        'env_air_quality': 90,
        'body_temperature': 38.2,        # 고열
        'heart_rate': 110,               # 빈맥
        'oxygen_saturation': 92,         # 저산소포화도
        'existing_asthma': 0,
        'existing_diabetes': 1,          # 당뇨 보유
        'existing_hypertension': 1,      # 고혈압 보유
        'existing_heart_disease': 0,
        'existing_respiratory': 0,
        'existing_skin_condition': 0,
        'existing_allergy': 0,
        'age': 24,
        'bmi': 25.2,
        'stress_level': 8,               # 고스트레스
        'sleep_hours': 5,                # 수면부족
        'exercise_intensity': 4          # 고강도 운동
    }
    
    # 5단계: 질병 위험도 예측 실행
    result = predictor.predict_diseases(new_soldier)
    
    # 6단계: 결과 출력 및 해석
    print("\n" + "=" * 60)
    print("질병 위험도 예측 결과")
    print("=" * 60)
    print(f"병사명: {result['soldier_id']}")
    print(f"생체정보:")
    print(f"   - 체온: {result['vital_signs']['body_temperature']}℃")
    print(f"   - 심박수: {result['vital_signs']['heart_rate']}bpm")
    print(f"   - 산소포화도: {result['vital_signs']['oxygen_saturation']}%")
    
    if result['high_risk_diseases']:
        print(f"\n고위험 질병: {len(result['high_risk_diseases'])}개")
        for risk in result['predicted_risks']:
            print(f"   - {risk['disease']}: {risk['risk_level']} (확률: {risk['probability']:.2f})")
        
        print(f"\n권장사항:")
        for i, rec in enumerate(result['recommendations'], 1):
            print(f"   {i}. {rec}")
    else:
        print("\n현재 특별한 위험 요소가 감지되지 않았습니다.")
    
    print("=" * 60)

# 메인 실행 부분
if __name__ == "__main__":
    # 예시 함수 실행
    example_usage()
