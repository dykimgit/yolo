"""YOLO 추론과 결과 저장. 웹 화면(app.py)과 명령줄에서 함께 쓴다.

명령줄 예:  .venv\\Scripts\\python.exe detector.py 사진.jpg
"""
import hashlib
import io
import json
import os
import platform
import re
import shutil
import sys
import threading
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

# 추론은 내 컴퓨터에서만 한다. ultralytics의 온라인 확인과 자동 설치를 끈다.
os.environ.setdefault("YOLO_OFFLINE", "True")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs" / "yolo"
MODELS = {"detect": "yolo26n.pt", "segment": "yolo26n-seg.pt"}
IMGSZ, DEVICE, CONFS = 640, "cpu", (0.25, 0.50)
MAX_SIDE = 1920  # 저장할 사진의 긴 변. 모델은 어차피 640으로 줄여서 본다
UNKNOWN = "적지 않음 (확인 필요)"
CODE_FILES = ("app.py", "detector.py", "templates/index.html", "requirements.txt")
COLORS = ["#0FA3A3", "#FF7A59", "#3D6BE5", "#E0A100", "#B0419B",
          "#4C9A2A", "#D7263D", "#7A5AF5", "#0081A7", "#A65E2E"]

_lock = threading.Lock()
_models = {}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_model(task):
    if task not in _models:
        path = BASE / "models" / MODELS[task]
        if not path.exists():
            raise FileNotFoundError(f"모델 파일이 없습니다: models/{path.name}")
        _models[task] = YOLO(str(path))
    return _models[task]


def predict(task, image, conf):
    """점수가 높은 순서로 대상 목록과 마스크(원본 크기)를 돌려준다."""
    opts = {"retina_masks": True} if task == "segment" else {}
    r = get_model(task).predict(image, imgsz=IMGSZ, device=DEVICE, conf=conf,
                                save=False, verbose=False, **opts)[0]
    scores = r.boxes.conf.numpy()
    masks = r.masks.data.numpy() > 0.5 if r.masks is not None else None
    items, item_masks = [], []
    for n, i in enumerate(np.argsort(-scores, kind="stable"), 1):
        cls = int(r.boxes.cls[i])
        x1, y1, x2, y2 = (round(float(v), 1) for v in r.boxes.xyxy[i])
        items.append({"id": n, "class_id": cls, "class_name": r.names[cls],
                      "score": round(float(scores[i]), 4),
                      "box_xyxy": [x1, y1, x2, y2]})
        if masks is not None:
            item_masks.append(masks[i])
    return items, item_masks


def draw(image, items, masks=()):
    """대상마다 번호·이름·점수를 적는다. 번호는 boxes.json의 id와 같다."""
    canvas = np.asarray(image).astype(np.float32)
    for item, mask in zip(items, masks):
        color = np.array(Image.new("RGB", (1, 1), COLORS[(item["id"] - 1) % len(COLORS)]))[0, 0]
        canvas[mask] = canvas[mask] * 0.45 + color * 0.55
    out = Image.fromarray(canvas.astype(np.uint8))
    d = ImageDraw.Draw(out)
    unit = max(out.size) / 1000
    line, font = max(2, round(3 * unit)), ImageFont.load_default(size=max(12, round(19 * unit)))
    for item in reversed(items):
        d.rectangle(item["box_xyxy"], outline=COLORS[(item["id"] - 1) % len(COLORS)], width=line)
    placed = []
    for item in items:
        color = COLORS[(item["id"] - 1) % len(COLORS)]
        x1, y1, x2, y2 = item["box_xyxy"]
        text = f"#{item['id']} {item['class_name']} {item['score']:.2f}"
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        w, h = r - l + 3 * line, b - t + 3 * line
        x = min(max(0, x1), max(0, out.width - w))
        y = y1 - h if y1 >= h else y1
        # 같은 물체를 두 번 찾으면 이름표가 겹쳐 가려지므로 아래로 옮긴다
        while any(x < a + c and a < x + w and y < b2 + e and b2 < y + h for a, b2, c, e in placed) and y + 2 * h < out.height:
            y += h
        placed.append((x, y, w, h))
        d.rectangle((x, y, x + w, y + h), fill="#1B2A41", outline=color)
        d.text((x + 1.5 * line - l, y + 1.5 * line - t), text, fill="white", font=font)
    return out


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def new_run_dir(name):
    stem = re.sub(r"[^\w-]+", "_", Path(name).stem).strip("_")[:40] or "image"
    base = f"{datetime.now():%Y%m%d-%H%M%S}_{stem}"
    for n in range(1, 100):
        path = OUT / (base if n == 1 else f"{base}-{n}")
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            continue
    raise RuntimeError("결과 폴더를 만들지 못했습니다.")


def analyze(data: bytes, name: str, source: str = "", license_: str = ""):
    """사진 한 장을 두 모델 × 두 기준 점수로 처리하고 전부 저장한다."""
    with Image.open(io.BytesIO(data)) as im:
        # 휴대폰 사진의 회전을 바로잡는다. 촬영 위치 같은 EXIF는 저장하지 않는다.
        upright = ImageOps.exif_transpose(im).convert("RGB")
    original_size = upright.size
    upright.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)  # 작은 사진은 그대로 둔다
    run = new_run_dir(name)
    try:
        buf = io.BytesIO()
        upright.save(buf, "JPEG", quality=95)
        (run / "input.jpg").write_bytes(buf.getvalue())
        with Image.open(run / "input.jpg") as im:  # 저장한 파일과 추론 입력을 같게 한다
            image = im.convert("RGB")

        results, timing = {}, {}
        for conf in CONFS:
            key = f"{conf:.2f}"
            folder = run / f"conf_{key}"
            (folder / "masks").mkdir(parents=True)
            entry = {}
            for task in MODELS:
                with _lock:
                    start = time.perf_counter()
                    items, masks = predict(task, image, conf)
                    timing[f"{task}_{key}"] = round((time.perf_counter() - start) * 1000)
                for item, mask in zip(items, masks):
                    cls = re.sub(r"\W+", "_", item["class_name"])
                    file = f"masks/{item['id']:03d}_{cls}.png"
                    Image.fromarray(mask.astype(np.uint8) * 255).save(folder / file)
                    item["mask_file"], item["mask_area_px"] = file, int(mask.sum())
                    x1, y1, x2, y2 = item["box_xyxy"]
                    item["mask_to_box_ratio"] = round(item["mask_area_px"] / max(1, (x2 - x1) * (y2 - y1)), 3)
                draw(image, items, masks).save(folder / f"{task}.jpg", quality=92)
                entry[task] = items
            write_json(folder / "boxes.json", {
                "conf": conf, "image": "../input.jpg",
                "image_size": {"width": image.width, "height": image.height},
                "box_format": "xyxy: [왼쪽 x, 위 y, 오른쪽 x, 아래 y], input.jpg의 픽셀 좌표",
                **entry})
            results[key] = entry

        for file in CODE_FILES:
            target = run / "code" / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BASE / file, target)

        manifest = {
            "run_id": run.name,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "input": {"original_name": Path(name).name, "source": source.strip() or UNKNOWN,
                      "share_condition": license_.strip() or UNKNOWN,
                      "original_width": original_size[0], "original_height": original_size[1],
                      "original_sha256": sha256(data), "saved_as": "input.jpg",
                      "saved_sha256": sha256(buf.getvalue()),
                      "width": image.width, "height": image.height,
                      "note": f"회전 보정, 긴 변 최대 {MAX_SIDE}px로 축소, EXIF 제거 후 JPEG(품질 95)로 저장. 이 파일로 추론함"},
            "models": {t: {"file": f, "sha256": sha256((BASE / "models" / f).read_bytes())}
                       for t, f in MODELS.items()},
            "packages": {"python": platform.python_version(),
                         **{p: version(p) for p in ("ultralytics", "torch", "torchvision",
                                                    "numpy", "pillow", "flask")}},
            "execution": {"location": "로컬 컴퓨터 (사진을 외부로 보내지 않음)",
                          "os": platform.platform(), "machine": platform.machine(),
                          "output_dir": run.relative_to(BASE).as_posix()},
            "settings": {"imgsz": IMGSZ, "device": DEVICE, "conf": list(CONFS),
                         "retina_masks": "segment 모델만 True (마스크를 input.jpg와 같은 크기로 저장)", "max_side": MAX_SIDE},
            "inference_ms": timing,
            "counts": {k: {t: len(v) for t, v in e.items()} for k, e in results.items()},
            "files": sorted(p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file()),
        }
        write_json(run / "manifest.json", manifest)
    except Exception:
        shutil.rmtree(run, ignore_errors=True)  # 방금 만든, 덜 끝난 폴더만 지운다
        raise
    return {"run_id": run.name, "results": results, "manifest": manifest, "reviews": []}


def load_run(run_id):
    """저장한 결과를 파일에서 다시 읽는다. 없는 이름이면 None."""
    if run_id not in list_runs():
        return None
    run = OUT / run_id
    read = lambda file: json.loads((run / file).read_text(encoding="utf-8"))
    results = {}
    for conf in CONFS:
        boxes = read(f"conf_{conf:.2f}/boxes.json")
        results[f"{conf:.2f}"] = {task: boxes[task] for task in MODELS}
    reviews = read("review.json") if (run / "review.json").exists() else []
    return {"run_id": run_id, "results": results, "manifest": read("manifest.json"), "reviews": reviews}


def list_runs():
    if not OUT.exists():
        return []
    return sorted((p.parent.name for p in OUT.glob("*/manifest.json")), reverse=True)


def add_review(run_id, entry):
    """원본 대조 기록을 review.json에 덧붙인다. 모델이 낸 결과는 고치지 않는다."""
    with _lock:
        reviews = load_run(run_id)["reviews"]
        reviews.append({"no": len(reviews) + 1, **entry,
                        "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds")})
        write_json(OUT / run_id / "review.json", reviews)
    return reviews


if __name__ == "__main__":
    if not 2 <= len(sys.argv) <= 4:
        sys.exit("사용법: python detector.py 사진파일 [출처] [공유조건]")
    photo = Path(sys.argv[1])
    done = analyze(photo.read_bytes(), photo.name, *sys.argv[2:])
    print(json.dumps(done["manifest"]["counts"], ensure_ascii=False))
    print("저장 위치:", done["manifest"]["execution"]["output_dir"])
