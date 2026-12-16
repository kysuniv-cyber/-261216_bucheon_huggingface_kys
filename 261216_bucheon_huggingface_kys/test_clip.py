from transformers import pipeline
from PIL import Image
from pathlib import Path
from collections import defaultdict


classifier = pipeline(
    "zero-shot-image-classification",
    model="openai/clip-vit-base-patch32"
)

BASE_DIR = Path(__file__).resolve().parent   # test_clip.py가 있는 폴더
img_path = BASE_DIR / "dataset-resized" / "glass" / "glass31.jpg"
image = Image.open(img_path).convert("RGB")

labels = [
    "a plastic water bottle",
    "a plastic food container",
    "a plastic jar",
    "a glass bottle",
    "a glass jar",
    "a glass food container",
    "a metal soda can",
    "a metal food can",
    "a cardboard box",
    "a sheet of paper",
    "a newspaper",
    "a battery",
    "food waste",
    "clothes",
    "shoes",
    "mixed household garbage",
    "an unrelated object"
]

results = classifier(
    image,
    candidate_labels=labels
)

for result in results[:3]:
    print(f"{result['label']}: {result['score']:.2%}")
    

category_scores = defaultdict(float)

for result in results:
    label = result["label"]
    score = result["score"]

    if "glass" in label:
        category = "유리"
    elif "plastic" in label:
        category = "플라스틱"
    elif "metal" in label:
        category = "금속"
    elif "cardboard" in label or "paper" in label or "newspaper" in label:
        category = "종이"
    elif "battery" in label:
        category = "폐건전지"
    elif "food waste" in label:
        category = "음식물"
    elif "clothes" in label:
        category = "의류"
    elif "shoes" in label:
        category = "신발"
    else:
        category = "기타"

    category_scores[category] += score

sorted_scores = sorted(
    category_scores.items(),
    key=lambda x: x[1],
    reverse=True
)

print("\n=== 재질별 분류 결과 ===")

for category, score in sorted_scores:
    print(f"{category}: {score:.2%}")