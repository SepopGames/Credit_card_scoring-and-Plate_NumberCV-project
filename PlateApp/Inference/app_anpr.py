import os
import time
import subprocess                     # ffmpeg для перекодирования в h264
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
import torch
from PIL import Image
from crnn_infer import load_model, infer_pil


app = FastAPI(title="ANPR API")
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
yolo = YOLO("detect_weights/best.pt")
ocr_model, ocr_tf, ocr_alphabet, ocr_blank = load_model("crnn_weights/crnn_lp.pt", device=DEVICE)

RUS2LAT = str.maketrans({"А":"A","В":"B","Е":"E","К":"K","М":"M","Н":"H","О":"O","Р":"P","С":"C","Т":"T","У":"Y","Х":"X"})

def read_text(roi_bgr: np.ndarray) -> str:
    """OCR для ROI (BGR → PIL)"""
    if roi_bgr is None or roi_bgr.size == 0:
        return ""
    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(roi_rgb)
    return infer_pil(ocr_model, ocr_tf, ocr_alphabet, ocr_blank, pil, device=DEVICE)

def normalize_plate_for_draw(s: str) -> str:
    """Приведение символов к латинице для рисования"""
    s_norm = s.translate(RUS2LAT)
    allowed = set("ABEKMHOPCTYX0123456789")
    return "".join(ch for ch in s_norm if ch in allowed)

def draw_box(img, xyxy, text=""):
    """Рисуем рамку и текст на кадре"""
    x1,y1,x2,y2 = map(int, xyxy)
    cv2.rectangle(img, (x1,y1), (x2,y2), (0,255,0), 2)
    if text:
        txt = normalize_plate_for_draw(text)
        cv2.putText(img, txt, (x1, max(0,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)


@app.post("/anpr/image")
async def anpr_image(image: UploadFile = File(...)):
    data = await image.read()
    arr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return JSONResponse({"text":"", "bboxes":[], "conf":0.0, "result_url":"", "error":"bad_image"})

    res = yolo.predict(source=frame, conf=0.45, imgsz=640, verbose=False)[0]
    if len(res.boxes) == 0:
        return JSONResponse({"text":"", "bboxes":[], "conf":0.0, "result_url":""})

    i = int(res.boxes.conf.argmax())
    x1,y1,x2,y2 = map(int, res.boxes.xyxy[i].cpu().numpy().tolist())
    conf = float(res.boxes.conf[i].cpu().item())

    h,w = frame.shape[:2]
    pad = 4
    x1 = max(0, x1-pad); y1 = max(0, y1-pad); x2 = min(w-1, x2+pad); y2 = min(h-1, y2+pad)
    if x2 <= x1 or y2 <= y1:
        return JSONResponse({"text":"", "bboxes":[], "conf":round(conf,3), "result_url":""})

    roi = frame[y1:y2, x1:x2]
    text = read_text(roi)

    out = frame.copy()
    draw_box(out, (x1,y1,x2,y2), text)

    filename = f"img_{int(time.time()*1000)}.jpg"
    out_path = os.path.join("static", filename)
    cv2.imwrite(out_path, out)

    return JSONResponse({
        "text": text, "bboxes":[[x1,y1,x2,y2]], "conf": round(conf,3),
        "result_url": f"/static/{filename}"
    })


@app.post("/anpr/video")
async def anpr_video(video: UploadFile = File(...), stride: int = 1):
    data = await video.read()
    in_path = os.path.join("static", f"in_{int(time.time()*1000)}.mp4")
    with open(in_path, "wb") as f:
        f.write(data)

    cap = cv2.VideoCapture(in_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if not fps or fps < 1:
        fps = 25
    w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    vid_name = f"vid_{int(time.time()*1000)}.mp4"
    out_path = os.path.join("static", vid_name)              
    tmp_out  = os.path.join("static", f"tmp_{vid_name}")     

  
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")                
    writer = cv2.VideoWriter(tmp_out, fourcc, fps, (w, h))
    if not writer.isOpened():
        cap.release()
        return JSONResponse({"error":"writer_open_failed","result_url":""})

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_out = frame.copy()  
        if idx % stride == 0:
            res = yolo.predict(source=frame, conf=0.45, imgsz=640, verbose=False)[0]
            if len(res.boxes):
                j = int(res.boxes.conf.argmax())
                x1,y1,x2,y2 = map(int, res.boxes.xyxy[j].cpu().numpy().tolist())
                pad = 4
                x1 = max(0, x1-pad); y1 = max(0, y1-pad)
                x2 = min(w-1, x2+pad); y2 = min(h-1, y2+pad)
                if x2 > x1 and y2 > y1:
                    roi = frame[y1:y2, x1:x2]
                    text = read_text(roi)
                    draw_box(frame_out, (x1,y1,x2,y2), text)

        writer.write(frame_out)
        idx += 1

    writer.release()
    cap.release()

    if not os.path.exists(tmp_out) or os.path.getsize(tmp_out) == 0:
        return JSONResponse({"error":"empty_output_tmp","result_url":""})

    h264_out = os.path.join("static", f"h264_{vid_name}")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", tmp_out,
                "-vcodec", "libx264",     
                "-pix_fmt", "yuv420p",    
                "-movflags", "+faststart",
                "-preset", "veryfast",    
                "-crf", "22",             
                h264_out
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    except subprocess.CalledProcessError:
        return JSONResponse({"error":"ffmpeg_h264_failed","result_url":""})

    os.replace(h264_out, out_path)

 
    try:
        os.remove(tmp_out)
    except OSError:
        pass

    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        return JSONResponse({"error":"empty_output_final","result_url":""})

    return JSONResponse({"result_url": f"/static/{vid_name}"})


@app.get("/video/{name}")
def get_video(name: str):
    path = os.path.join("static", name)
    return FileResponse(path, media_type="video/mp4")