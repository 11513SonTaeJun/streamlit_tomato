import streamlit as st
import pandas as pd
import joblib  # 또는 pickle (모델 로드용)

# 1. 페이지 설정 및 제목
st.set_page_config(page_title="착과율 예측 시스템", layout="centered")
st.title("농장 내부 환경 기반 착과율 예측")
st.markdown("내부 온도, 습도, 지온을 입력하여 예상되는 착과율을 확인하세요.")

# 2. 모델 로드 (학습된 rf_model 파일이 있다고 가정)
# 만약 코드 상단에 모델 정의가 되어 있다면 이 부분은 생략 가능합니다.
@st.cache_resource
def load_model():
    # 저장된 모델 파일 경로를 입력하세요 (예: 'rf_model.pkl')
    model = joblib.load('tomato_model.pkl') 
    return model
    pass

rf_model = load_model()

# 3. 사용자 입력 섹션 (사이드바 활용)
st.sidebar.header("환경 데이터 입력")

with st.sidebar:
    temp = st.number_input("내부온도 (℃)", value=20.0, step=0.1)
    humidity = st.number_input("내부습도 (%)", value=50.0, step=0.1)
    soil_temp = st.number_input("지온 (℃)", value=15.0, step=0.1)
    
    predict_btn = st.button("예측하기")

# 4. 예측 및 결과 출력
if predict_btn:
    # DataFrame으로 변환 (기존 로직 유지)
    input_data = pd.DataFrame([[temp, humidity, soil_temp]], 
                              columns=['내부온도', '내부습도', '지온'])
    
    # 예측 수행
    # 주의: rf_model이 메모리에 로드되어 있어야 합니다.
    try:
        predicted = rf_model.predict(input_data)
        
        # 결과 대시보드 구성
        st.divider()
        col1, col2, col3 = st.columns(3)
        col1.metric("온도", f"{temp}℃")
        col2.metric("습도", f"{humidity}%")
        col3.metric("지온", f"{soil_temp}℃")
        
        st.success(f"예상 착과율 : {predicted[0]:.1f}%")
        
        # 진행 바 표시 (시각적 효과)
        st.progress(min(int(predicted[0]), 100))
        
    except NameError:
        st.error("모델(rf_model)이 정의되지 않았습니다. 모델 로드 코드를 확인해주세요.")