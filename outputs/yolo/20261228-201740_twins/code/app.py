"""로컬 YOLO 웹 서비스.  실행: .venv\\Scripts\\python.exe app.py  →  http://127.0.0.1:5000"""
from pathlib import Path

import ultralytics
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

import detector

HOST, PORT = "127.0.0.1", 5000  # 이 컴퓨터에서만 접속할 수 있다
VERDICTS = ("맞음", "오탐", "놓침", "경계 오류", "확인 필요")
SAMPLE = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=30 * 1024 * 1024, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
app.json.ensure_ascii = False
app.json.sort_keys = False


@app.get("/")
def index():
    return render_template("index.html", confs=[f"{c:.2f}" for c in detector.CONFS],
                           imgsz=detector.IMGSZ, device=detector.DEVICE, models=detector.MODELS, verdicts=VERDICTS,
                           colors=detector.COLORS)


@app.before_request
def only_this_page():
    if request.method == "POST" and request.headers.get("X-Local-App") != "yolo":  # 다른 웹사이트가 보낸 요청을 막는다
        return jsonify(error="이 화면에서 보낸 요청만 처리합니다."), 403


@app.post("/api/analyze")
def analyze():
    if request.form.get("sample") == "bus":
        data, name = SAMPLE.read_bytes(), "bus.jpg"
        source = "Ultralytics 예제 사진 (https://ultralytics.com/images/bus.jpg)"
        share = "ultralytics 패키지(AGPL-3.0)에 포함된 파일. 사진 자체의 이용 조건은 확인 필요"
    else:
        file = request.files.get("photo")
        if not file or not file.filename:
            return jsonify(error="사진을 먼저 골라 주세요."), 400
        data, name = file.read(), file.filename
        source, share = (request.form.get(k, "")[:300] for k in ("source", "share"))
    try:
        return jsonify(detector.analyze(data, name, source, share))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as e:
        app.logger.warning("처리 실패: %r", e)
        if isinstance(e, FileNotFoundError):
            return jsonify(error=str(e)), 500
        return jsonify(error="사진을 열거나 저장하지 못했습니다. JPG, PNG, WebP 사진인지 확인해 주세요."), 400


@app.get("/api/runs")
def runs():
    return jsonify(detector.list_runs())


@app.get("/api/runs/<run_id>")
def run(run_id):
    found = detector.load_run(run_id)
    return jsonify(found) if found else (jsonify(error="저장된 결과를 찾지 못했습니다."), 404)


@app.post("/api/runs/<run_id>/review")
def review(run_id):
    if run_id not in detector.list_runs():
        return jsonify(error="저장된 결과를 찾지 못했습니다."), 404
    sent = request.get_json()
    entry = {k: str(sent.get(k, "")).strip()[:1000] for k in ("target", "location", "verdict", "finding", "action")}
    if entry["verdict"] not in VERDICTS or not entry["location"] or not entry["finding"]:
        return jsonify(error="판정, 원본에서의 위치, 발견한 내용을 적어 주세요."), 400
    return jsonify(detector.add_review(run_id, entry))


@app.get("/outputs/<path:file>")
def outputs(file):
    return send_from_directory(detector.OUT, file)


@app.errorhandler(Exception)
def failed(e):
    if isinstance(e, HTTPException):
        text = "사진은 30MB까지 올릴 수 있습니다." if e.code == 413 else e.description
        return jsonify(error=text), e.code
    app.logger.exception("처리 중 오류")
    return jsonify(error="처리 중 오류가 났습니다. 서버 창의 기록을 확인해 주세요."), 500


if __name__ == "__main__":
    for task in detector.MODELS:
        detector.get_model(task)
    print(f"YOLO 서비스: http://{HOST}:{PORT}", flush=True)
    app.run(HOST, PORT, threaded=True)
