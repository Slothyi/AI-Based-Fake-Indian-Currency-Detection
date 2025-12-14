# prepare_serial_chars.py
import os
import cv2
import numpy as np
from pathlib import Path
from serial_extractor import heuristic_serial_rois, extract_serial_tesseract

DATASET_DIR = Path("dataset")    # expects dataset/train and dataset/test
OUT_LABELED = Path("dataset_chars/real_labeled")
OUT_UNLABELED = Path("dataset_chars/real_unlabeled")
RESIZE_TO = (32, 32)
MIN_CHAR_W = 6

OUT_LABELED.mkdir(parents=True, exist_ok=True)
OUT_UNLABELED.mkdir(parents=True, exist_ok=True)

def segment_characters_from_roi(roi_gray):
    """Segment characters from a thresholded ROI gray image. Returns list of crops (numpy arrays)."""
    if len(roi_gray.shape) == 3:
        gray = cv2.cvtColor(roi_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi_gray.copy()

    # increase contrast slightly
    gray = cv2.equalizeHist(gray)

    # Otsu
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ensure text is dark on light BG
    if np.sum(th == 0) > np.sum(th == 255):
        th = cv2.bitwise_not(th)

    # morphological open/close to clean
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    # vertical projection based segmentation
    proj = np.sum(255 - th, axis=0)
    # smoothing
    proj_s = cv2.GaussianBlur(proj.astype(np.float32), (9,1), 0)
    thr = max(5.0, proj_s.max() * 0.12)
    mask = proj_s > thr

    segments = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            end = i
            if end - start >= MIN_CHAR_W:
                segments.append((start, end))
            start = None
    if start is not None:
        end = len(mask)
        if end - start >= MIN_CHAR_W:
            segments.append((start, end))

    # fallback to contour method if not enough segments
    if len(segments) < 3:
        contours, _ = cv2.findContours(255 - th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rects = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 10]
        rects = sorted(rects, key=lambda x: x[0])
        segments = []
        for (x,y,w,h) in rects:
            segments.append((x, x + w))

    crops = []
    h = th.shape[0]
    for (x1, x2) in segments:
        x1c = max(0, int(x1 - 2))
        x2c = min(th.shape[1], int(x2 + 2))
        crop = th[:, x1c:x2c]
        try:
            crop_resized = cv2.resize(crop, RESIZE_TO, interpolation=cv2.INTER_AREA)
            crops.append(crop_resized)
        except:
            continue
    return crops

def process_image_file(img_path, counter_start=0):
    img = cv2.imread(str(img_path))
    if img is None:
        return 0,0
    rois = heuristic_serial_rois(img)
    if not rois:
        return 0,0

    labeled = 0
    unlabeled = 0
    for roi in rois:
        # convert ROI to gray for tesseract and segmentation
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        cropped_chars = segment_characters_from_roi(gray)
        if not cropped_chars:
            continue

        # try tesseract weak labeling on the ROI (line)
        ttext = extract_serial_tesseract(roi)
        if ttext and len(ttext) == len(cropped_chars):
            # map each crop to char
            for idx, crop in enumerate(cropped_chars):
                ch = ttext[idx]
                ch = ch.upper()
                if not ch.isalnum():
                    # fallback to unlabeled
                    fname = OUT_UNLABELED / f"{img_path.stem}_{counter_start}_{idx}.png"
                    cv2.imwrite(str(fname), crop)
                    unlabeled += 1
                else:
                    dst = OUT_LABELED / ch
                    dst.mkdir(parents=True, exist_ok=True)
                    fname = dst / f"{img_path.stem}_{counter_start}_{idx}_{ch}.png"
                    cv2.imwrite(str(fname), crop)
                    labeled += 1
        else:
            # save all crops as unlabeled (user can move them to labeled folders)
            for idx, crop in enumerate(cropped_chars):
                fname = OUT_UNLABELED / f"{img_path.stem}_{counter_start}_{idx}.png"
                cv2.imwrite(str(fname), crop)
                unlabeled += 1
        counter_start += 1

    return labeled, unlabeled

def run_on_dataset(base_dir=DATASET_DIR):
    total_l = total_u = 0
    i = 0
    for split in ("train","test"):
        split_dir = base_dir / split
        if not split_dir.exists():
            continue
        for denom in os.listdir(split_dir):
            denom_dir = split_dir / denom
            if not denom_dir.exists():
                continue
            for cls in ("real","fake"):
                cls_dir = denom_dir / cls
                if not cls_dir.exists():
                    continue
                for f in os.listdir(cls_dir):
                    if not f.lower().endswith((".jpg",".jpeg",".png")):
                        continue
                    p = cls_dir / f
                    l,u = process_image_file(p, counter_start=i)
                    total_l += l
                    total_u += u
                    i += 1
                    if i % 100 == 0:
                        print(f"Processed {i} images. Labeled: {total_l}, Unlabeled: {total_u}")
    print("Done. Total labeled:", total_l, "Total unlabeled:", total_u)

if __name__ == "__main__":
    run_on_dataset()
