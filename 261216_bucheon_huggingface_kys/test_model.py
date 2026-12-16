from transformers import pipeline
from pathlib import Path
from PIL import Image
from recycle_info import RECYCLE_INFO

classifier = pipeline(
    "image-classification",
    model="dima806/garbage_types_image_detection"
)

BASE_DIR = Path(__file__).resolve().parent   # test_clip.py가 있는 폴더
img_path = BASE_DIR / "dataset-resized" / "glass" / "glass31.jpg"
image = Image.open(img_path).convert("RGB")

results = classifier(image, top_k=3)

for result in results:
    label = result["label"].lower()
    score = result["score"]

    info = RECYCLE_INFO.get(label, {
        "name": "분류 불가",
        "method": "배출 방법을 직접 확인하세요."
    })

    print(f"분류: {info['name']}")
    print(f"신뢰도: {score:.2%}")
    print(f"배출 방법: {info['method']}")
    print("-" * 30)