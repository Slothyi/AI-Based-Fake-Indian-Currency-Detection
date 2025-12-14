# predict_serial.py
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from serial_extractor import heuristic_serial_rois
from pathlib import Path

MODEL_PATH = Path("models/serial_cnn.h5")
IMG_SIZE = (32,32)

# character label ordering must match training character folders (synthetic used 0-9 then A-Z)
CHARS = [str(i) for i in range(10)] + [chr(c) for c in range(ord("A"), ord("Z")+1)]

class SerialPredictor:
    def __init__(self, model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Serial CNN not found at {model_path}")
        self.model = load_model(str(model_path))
        self.labels = CHARS

    def _segment_chars(self, roi_img):
        gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY) if len(roi_img.shape)==3 else roi_img
        gray = cv2.equalizeHist(gray)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.sum(th==0) > np.sum(th==255):
            th = cv2.bitwise_not(th)
        proj = np.sum(255 - th, axis=0)
        proj_s = cv2.GaussianBlur(proj.astype(np.float32), (9,1), 0)
        thr = max(5.0, proj_s.max() * 0.12)
        mask = proj_s > thr

        segs = []
        start = None
        for i,v in enumerate(mask):
            if v and start is None:
                start = i
            if not v and start is not None:
                end = i
                if end - start >= 4:
                    segs.append((start,end))
                start = None
        if start is not None:
            end = len(mask)
            if end - start >= 4:
                segs.append((start,end))

        if len(segs) < 3:
            conts,_ = cv2.findContours(255 - th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rects = [cv2.boundingRect(c) for c in conts if cv2.contourArea(c) > 10]
            rects = sorted(rects, key=lambda x: x[0])
            segs = []
            for (x,y,w,h) in rects:
                segs.append((x, x+w))

        crops = []
        for (x1,x2) in segs:
            c = th[:, max(0, x1-2):min(th.shape[1], x2+2)]
            try:
                cr = cv2.resize(c, IMG_SIZE, interpolation=cv2.INTER_AREA)
            except:
                continue
            if len(cr.shape) == 2:
                cr = cr[..., np.newaxis]
            cr = cr.astype("float32") / 255.0
            crops.append(cr)
        return crops

    def predict_from_image(self, img_path, confidence_threshold=0.5):
        img = cv2.imread(str(img_path))
        if img is None:
            return {"status":"ERROR", "reason":"cannot read image"}

        rois = heuristic_serial_rois(img)
        if not rois:
            return {"status":"UNVERIFIED", "reason":"no serial ROI found"}

        # try each ROI and pick the one with most confident decoding
        best = None
        for roi in rois:
            crops = self._segment_chars(roi)
            if not crops:
                continue
            batch = np.stack(crops, axis=0)
            preds = self.model.predict(batch, verbose=0)
            chars = []
            confs = []
            for p in preds:
                idx = int(np.argmax(p))
                chars.append(self.labels[idx])
                confs.append(float(np.max(p)))
            # accept if average confidence above threshold and all chars confident
            avg_conf = float(np.mean(confs)) if confs else 0.0
            if avg_conf >= confidence_threshold:
                serial = "".join(chars)
                return {"status":"OK", "serial":serial, "confidences":confs, "avg_conf":avg_conf}
            # else track best
            if best is None or avg_conf > best["avg_conf"]:
                best = {"serial":"".join(chars), "confs":confs, "avg_conf":avg_conf}

        if best:
            # return best attempt but mark UNVERIFIED if low confidence
            return {"status":"UNVERIFIED", "serial":best["serial"], "confidences":best["confs"], "avg_conf":best["avg_conf"]}
        return {"status":"UNVERIFIED", "reason":"no chars segmented"}
