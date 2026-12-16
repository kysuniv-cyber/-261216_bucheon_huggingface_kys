import torch
from transformers import pipeline
from collections import defaultdict
from PIL import ImageOps
from dotenv import load_dotenv

load_dotenv()

# ==========================================
# 1. 분류 카테고리 및 Zero-shot 후보 정의
# 카테고리별 후보 개수를 5개로 통일
# ==========================================

CATEGORIES = {

    # 플라스틱
    "plastic": [
        "a plastic water bottle",
        "a disposable plastic plate or bowl",
        "a transparent plastic food container",
        "a plastic cup or plastic tray",
        "a plastic bag or plastic packaging"
    ],

    # 유리
    "glass": [
        "a glass beverage bottle",
        "a transparent glass jar",
        "a glass drinking cup",
        "a glass plate or glass bowl",
        "a glass food container"
    ],

    # 금속
    "metal": [
        "an aluminum soda can",
        "a steel food can",
        "a metal container",
        "a metal lid or bottle cap",
        "an aluminum foil tray"
    ],

    # 종이
    "paper": [
        "a sheet of paper or newspaper",
        "a disposable paper plate or paper bowl",
        "a disposable paper cup",
        "a paper bag",
        "a molded paper food container"
    ],

    # 골판지
    "cardboard": [
        "a corrugated cardboard box",
        "a flattened cardboard box",
        "a cardboard shipping package",
        "a piece of brown corrugated cardboard",
        "a cardboard packaging carton"
    ],

    # 폐건전지
    "battery": [
        "an AA alkaline battery",
        "an AAA alkaline battery",
        "a button cell battery",
        "a rechargeable battery",
        "a rectangular nine volt battery"
    ],

    # 유기성 폐기물
    "biological": [
        "fruit peels or vegetable scraps",
        "leftover cooked food",
        "a banana peel",
        "discarded spoiled food",
        "organic kitchen food waste"
    ],

    # 의류
    "clothes": [
        "a used cotton shirt",
        "a pair of old trousers",
        "a discarded jacket",
        "used socks or fabric clothing",
        "a pile of unwanted clothes"
    ],

    # 신발
    "shoes": [
        "a pair of used sneakers",
        "an old leather shoe",
        "a pair of worn sandals",
        "a discarded boot",
        "a used slipper"
    ],

    # 일반 폐기물 추정
    "trash": [
        "a used dirty tissue",
        "a used disposable face mask",
        "a used disposable diaper",
        "mixed dirty household garbage",
        "a discarded cigarette butt"
    ],

    # 지원하지 않는 품목 / 기타
    "unknown": [
        "a ceramic plate or porcelain bowl",
        "a wooden object",
        "a stone or rock",
        "an electronic device",
        "an unrelated household object"
    ]
}


# ==========================================
# 2. 세부 품목 → 카테고리 매핑
# ==========================================

LABEL_MAP = {
    label: category
    for category, labels in CATEGORIES.items()
    for label in labels
}

CANDIDATE_LABELS = list(LABEL_MAP.keys())


# ==========================================
# 3. Hugging Face CLIP 모델 로드
# ==========================================

def load_model():

    device = 0 if torch.cuda.is_available() else -1

    model = pipeline(
        task="zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device=device
    )

    return model


# ==========================================
# 4. 이미지 전처리
# ==========================================

def preprocess_image(image):

    # 스마트폰 이미지 회전 정보 보정
    image = ImageOps.exif_transpose(image)

    # RGB 이미지로 통일
    image = image.convert("RGB")

    return image


# ==========================================
# 5. CLIP 이미지 분류 및 재질별 점수 통합
# ==========================================

def classify_image(model, image):

    image = preprocess_image(image)

    # Zero-shot 이미지 분류
    results = model(
        image,
        candidate_labels=CANDIDATE_LABELS
    )

    # 카테고리별 점수 저장
    category_scores = defaultdict(float)

    # 모든 카테고리 초기화
    for category in CATEGORIES:
        category_scores[category] = 0.0

    # 세부 품목 점수 합산
    for result in results:

        label = result["label"]
        score = float(result["score"])

        category = LABEL_MAP.get(label, "unknown")

        category_scores[category] += score

    # 점수가 높은 순서대로 정렬
    sorted_scores = sorted(
        category_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return sorted_scores