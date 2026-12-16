import streamlit as st
from PIL import Image
from io import BytesIO
import hashlib

from classifier import load_model, classify_image
from recycle_info import RECYCLE_INFO


st.set_page_config(
    page_title="버려도 될까?",
    page_icon="♻️",
    layout="centered"
)


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def analyze_image(image_bytes):
    image = Image.open(BytesIO(image_bytes)).convert("RGB")
    return classify_image(get_model(), image)


# 분류별 정보
INFO = RECYCLE_INFO.copy()

INFO["glass"] = {
    "name": "유리류",
    "method": "유리병의 내용물을 비우고 분리배출하세요."
}

INFO["unknown"] = {
    "name": "분류 불가",
    "method": "품목과 배출 방법을 직접 확인하세요."
}


# 메인 화면
st.title("♻️ 버려도 될까?")
st.write("AI가 알려주는 올바른 분리배출 방법")

source = st.radio(
    "이미지 입력 방법",
    ["사진 업로드", "카메라 촬영"],
    horizontal=True
)

if source == "사진 업로드":
    uploaded_file = st.file_uploader(
        "분석할 사진을 선택하세요.",
        type=["jpg", "jpeg", "png", "webp"]
    )
else:
    uploaded_file = st.camera_input("쓰레기를 촬영하세요.")


if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    image_id = hashlib.sha256(image_bytes).hexdigest()

    col1, col2 = st.columns([1, 1.4])

    with col1:
        st.subheader("📷 분석 이미지")
        st.image(image, width=300)

    with col2:
        with st.spinner("AI가 재질을 분석하고 있어요..."):
            results = analyze_image(image_bytes)

        best_label, best_score = results[0]
        best_info = INFO[best_label]

        st.subheader("🔍 AI 분석 결과")
        st.metric("예측 재질", best_info["name"])
        st.metric("분류 점수", f"{best_score:.2%}")
        st.progress(float(best_score))

        if best_score < 0.7:
            st.warning("분류 결과가 불확실해요. 재질을 확인해 주세요.")

        st.subheader("재질별 분석 결과")

        for label, score in results[:3]:
            st.write(f"{INFO[label]['name']} : {score:.2%}")
            st.progress(float(score))


    st.divider()

    # 사용자가 재질 확인 및 수정
    st.subheader("✅ 분류 결과 확인")

    options = [label for label, _ in results]

    selected = st.selectbox(
        "실제 재질을 선택해 주세요.",
        options=options,
        format_func=lambda label: INFO[label]["name"],
        key=f"select_{image_id}"
    )

    if st.checkbox(
        "선택한 재질이 맞습니다.",
        key=f"confirm_{image_id}"
    ):
        st.success(f"선택한 재질: {INFO[selected]['name']}")

        st.subheader("♻️ 분리배출 방법")
        st.info(INFO[selected]["method"])


st.divider()

st.caption(
    "AI 분석 결과는 참고용입니다. "
    "정확한 배출 방법은 지역별 기준을 확인해 주세요."
)