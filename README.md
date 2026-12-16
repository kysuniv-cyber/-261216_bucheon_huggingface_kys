# 261216_bucheon_huggingface_kis

## ♻️ 버려도 될까?

Hugging Face의 CLIP 모델을 활용하여 폐기물 사진의 재질을 추정하고, 사용자가 재질을 확인한 후 분리배출 방법을 안내하는 AI 서비스입니다.

## 기능

- 사진 업로드 및 카메라 촬영
- CLIP 기반 Zero-shot 이미지 분류
- 11개 카테고리와 55개 세부 후보 문구 활용
- 카테고리별 분류 점수 통합 및 상위 3개 결과 시각화
- 불확실한 분석 결과 경고 및 사용자 직접 분류 수정
- 확인된 재질에 따른 분리배출 안내
- 모델 및 분석 결과 캐싱
- CPU/GPU 환경 자동 선택

## 파일 구성

```text
261216_bucheon_huggingface_kis/
├── app.py               # Streamlit 서비스 화면
├── classifier.py        # CLIP 모델 및 분류 후처리
├── recycle_info.py      # 분리배출 정보
├── test_model.py        # 기존 ViT 모델 테스트
├── test_clip.py         # CLIP 모델 테스트
├── requirements.txt    # 의존성 목록
├── .gitignore           # Git 업로드 제외 규칙
├── docs/                # 실행 화면 이미지
└── README.md            # 프로젝트 설명
```

`.env`는 로컬에서만 관리하며 GitHub에 업로드하지 않습니다.

## 설치

Python 가상환경을 활성화하고 프로젝트 경로에서 다음을 실행합니다.

```bash
pip install -r requirements.txt
```

## HF 토큰 설정 (HF_TOKEN)

공개 모델은 토큰 없이도 사용할 수 있습니다. 인증이 필요할 경우 [Hugging Face 토큰 설정](https://huggingface.co/settings/tokens)에서 Read 권한 토큰을 발급받아 프로젝트 루트의 `.env` 파일에 설정합니다.

```env
HF_TOKEN=your_huggingface_token
```

`classifier.py`에서 `python-dotenv`의 `load_dotenv()`로 환경 변수를 읽도록 설정합니다. 토큰이 들어 있는 `.env` 파일은 반드시 `.gitignore`에 등록합니다.

## 실행

```bash
streamlit run app.py
```

브라우저에서 http://localhost:8501 에 접속합니다.

## 동작 흐름도 (Flowchart)

```mermaid
flowchart TD
    A[사용자 접속] --> B{이미지 입력 방식}
    B --> C[사진 업로드]
    B --> D[카메라 촬영]
    C --> E[이미지 전처리]
    D --> E
    E --> F[CLIP Zero-shot 이미지 분류]
    G[55개 후보 문구] --> F
    F --> H[세부 품목별 예측 점수]
    H --> I[카테고리별 점수 통합]
    I --> J[상위 3개 결과 시각화]
    J --> K{사용자 재질 확인}
    K -->|일치| L[재질 확정]
    K -->|불일치| M[사용자 직접 수정]
    M --> L
    L --> N[분리배출 방법 안내]
```

## 실행 화면

<!-- docs 폴더에 아래 파일명으로 실제 실행 화면을 저장한 뒤 이미지 링크를 활성화하세요. -->

### 1. 메인 화면

<!-- ![메인 화면](docs/01_main.png) -->

### 2. AI 이미지 분석

<!-- ![이미지 분석](docs/02_analysis.png) -->

### 3. 분류 결과 확인 및 수정

<!-- ![결과 확인](docs/03_confirm.png) -->

### 4. 분리배출 방법 안내

<!-- ![분리배출 안내](docs/04_result.png) -->

## 사용 모델

| 항목 | 내용 |
|---|---|
| 최종 모델 | openai/clip-vit-base-patch32 |
| 모델 구조 | CLIP / Vision Transformer |
| Task | Zero-shot Image Classification |
| 프레임워크 | PyTorch, Transformers |
| 분류 카테고리 | 11개 |
| 후보 문구 | 55개 |

- 모델 링크: https://huggingface.co/openai/clip-vit-base-patch32
- 비교 모델: https://huggingface.co/dima806/garbage_types_image_detection

### 모델 개선 과정

1. 기존 ViT 모델의 이미지 분류 결과 및 낮은 점수 확인
2. CLIP 기반 Zero-shot 분류 모델 도입
3. 오분류 사례를 기반으로 품목별 후보 문구 확장
4. 세부 품목의 점수를 카테고리 단위로 통합
5. 11개 카테고리별 후보 수를 5개씩 균등하게 조정
6. 모델 오분류에 대응하기 위한 사용자 확인 및 수정 기능 구현

### 한계점

- 사진만으로 코팅 여부, 오염 상태, 복합 재질을 정확하게 판단하기 어렵습니다.
- 분류 점수는 후보 문구에 따른 상대 점수이며 실제 정확도를 의미하지 않습니다.
- 전체 모델 정확도에 대한 정량 평가는 진행하지 않았습니다.
- 분리배출 방법은 참고용이며 실제 배출 시 지자체 기준을 확인해야 합니다.

