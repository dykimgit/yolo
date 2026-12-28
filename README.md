# yolo

사진을 올리면 객체 탐지의 박스와 이미지 분할의 마스크를 보여 주는 로컬 웹 서비스입니다.
기준 점수(conf) 0.25와 0.50의 결과를 나란히 비교하고, 원본과 대조한 기록을 남깁니다.

- 결과 해석과 원본 대조: [REVIEW.md](REVIEW.md)
- 화면 캡처 (bus.jpg): [원본과 대조](docs/bus-screen-1-live.png) · [마스크 비교](docs/bus-screen-2-mask-compare.png)
- 화면 캡처 (twins.jpg): [원본과 대조](docs/screen-1-live.png) · [마스크 비교](docs/screen-2-mask-compare.png) · [박스 비교](docs/screen-3-box-compare.png)

## 설치 (처음 한 번, PowerShell)

Python 3.12가 필요합니다.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
mkdir models
cd models
..\.venv\Scripts\python.exe -c "from ultralytics.utils.downloads import attempt_download_asset as d; d('yolo26n.pt'); d('yolo26n-seg.pt')"
cd ..
```

## 실행

```powershell
.venv\Scripts\python.exe app.py
```

브라우저에서 http://127.0.0.1:5000 을 엽니다. 끝낼 때는 서버 창에서 Ctrl+C를 누릅니다.
화면 없이 실행하려면 `.venv\Scripts\python.exe detector.py 사진.jpg "출처" "공유 조건"`을 씁니다.

## 쓰는 방법

1. 사진을 고르고 출처와 공유 조건을 적은 뒤 **분석하기**를 누릅니다.
2. **원본과 대조**에서 슬라이더로 기준 점수를 0.25~0.95 사이로 바꿉니다. 표에서 대상을 고르면 그 박스와 JSON이 함께 표시됩니다.
3. **비교** 화면에서 0.25와 0.50으로 각각 실행한 결과를 나란히 봅니다.
4. 발견한 오류를 **원본 대조 기록**에 남깁니다.

지난 결과는 **저장한 결과 다시 열기**에서 고릅니다. 이때 화면의 마스크는 저장된 PNG 파일을 다시 읽어 그립니다.

## 실행 위치와 선택 이유

| 선택 | 이유 |
|---|---|
| 내 컴퓨터에서 실행 | 사람이 찍힌 사진을 외부 서버로 보내지 않기 위해서. 서버도 `127.0.0.1`로만 열림 |
| `device=cpu` | GPU 없이도 다시 실행할 수 있음. 사진 한 장씩 보는 용도라 속도도 충분함 (걸린 시간은 manifest의 `inference_ms`) |
| `yolo26n.pt`와 `yolo26n-seg.pt` | 위치와 개수는 박스로, 윤곽과 면적은 마스크로 답하므로 두 모델을 비교. 가장 작은 n 모델이라 CPU에 알맞지만, 큰 모델보다 놓치거나 틀리는 대상이 많을 수 있음 |
| `imgsz=640` | 과제에서 정한 값. 사진을 줄여서 보므로 작은 대상에는 불리함 |
| `conf=0.25`와 `0.50` | 낮은 기준은 덜 놓치고, 높은 기준은 오탐이 준다. twins.jpg에서 0.50은 hot dog 오탐을 없앴지만 실제로 있는 바나나도 놓침 |
| `retina_masks=True` | 마스크를 사진과 같은 크기로 저장해 원본 위에 바로 겹쳐 보기 위해서 |
| 긴 변 1920px로 축소 | 5760px 사진의 결과를 그대로 저장하면 파일이 너무 커서. 좌표는 줄인 `input.jpg` 기준 |

## 저장 결과

사진을 분석할 때마다 `outputs/yolo/날짜-시각_파일이름/`이 새로 생깁니다.

| 파일 | 내용 |
|---|---|
| `input.jpg` | 추론에 쓴 사진 (회전 보정, 긴 변 최대 1920px, EXIF 제거) |
| `conf_0.25/`, `conf_0.50/` | 기준 점수별 결과 |
| ↳ `detect.jpg`, `segment.jpg` | 박스 그림, 마스크 그림 |
| ↳ `boxes.json` | 클래스, 점수, 박스 좌표(픽셀) |
| ↳ `masks/*.png` | 대상별 마스크 (흰색이 대상, `input.jpg`와 같은 크기) |
| `code/` | 실행한 코드의 사본 (기록용) |
| `review.json` | 원본 대조 기록 |
| `manifest.json` | 입력 파일과 출처·공유 조건, 모델·패키지 버전, 실행 위치, 설정 |

그림의 번호(#1, #2)는 같은 폴더의 `boxes.json`에 있는 `id`와 같습니다.

## 처리 범위와 한계

- 모델이 배운 80개 클래스만 찾습니다. 바구니, 빵, 망고는 클래스가 없어서 다른 이름으로 틀리거나 찾지 못합니다.
- 점수는 모델의 자신감이며, 맞을 확률이 아닙니다.
- 대조 기록은 사진 두 장을 눈으로 본 결과입니다. 모델의 전체 성능을 말해 주지 않습니다.

## 주의

- `outputs/`는 git에서 제외하지 않습니다. 공개하면 안 되는 사진의 결과는 커밋하지 마세요.
- 찾은 대상이 없다는 결과가 사진에 대상이 없다는 뜻은 아닙니다.
- Ultralytics는 AGPL-3.0 라이선스입니다. 배포하기 전에 조건을 확인하세요.
