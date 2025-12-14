# serial_extractor.py
import cv2
import numpy as np
import pytesseract

# If tesseract binary is not in PATH on Windows set:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def _preprocess_for_text(img, width=800):
    """Resize & convert to gray for more stable processing"""
    h, w = img.shape[:2]
    if w != width:
        scale = width / w
        img = cv2.resize(img, (width, int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray

def heuristic_serial_roi_from_image(img):
    """
    Heuristic detector for serial-number-like regions.
    Returns list of ROI images (color) from left->right order.
    Approach:
      - Resize to fixed width
      - Morphological ops to highlight text-like horizontal strokes
      - Find contours and pick elongated regions (wide, low height)
      - Return top candidate(s) ordered by width
    """
    orig = img.copy()
    img, gray = _preprocess_for_text(orig, width=1000)

    # morphological gradient to emphasize text edges
    grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)))

    # binarize
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # close horizontally to join characters
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25,3))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)

    # dilate a bit
    closed = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (5,3)), iterations=1)

    # find contours
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    h_img, w_img = gray.shape
    for c in cnts:
        x,y,wc,hc = cv2.boundingRect(c)
        area = wc * hc
        # heuristics: long horizontally, moderate height relative to image
        if wc > w_img * 0.15 and 10 <= hc <= h_img * 0.25:
            # extend bbox vertically a bit
            pad_y = int(hc * 0.3)
            y1 = max(0, y - pad_y)
            y2 = min(h_img, y + hc + pad_y)
            x1 = max(0, x - 5)
            x2 = min(w_img, x + wc + 5)
            roi = img[y1:y2, x1:x2]
            candidates.append((x1, roi))

    # If nothing found, fallback to scanning lower half (serial often near bottom on Indian notes)
    if not candidates:
        h2 = int(h_img * 0.6)
        crop = img[h2: h_img, :]
        # repeat some simple edge-based detection in the lower crop
        gray2 = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, bw2 = cv2.threshold(gray2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cnts2, _ = cv2.findContours(255 - bw2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts2:
            x,y,wc,hc = cv2.boundingRect(c)
            if wc > (w_img * 0.12) and hc < (h_img * 0.2):
                roi = crop[max(0,y-5):min(crop.shape[0], y+hc+5), max(0,x-5):min(crop.shape[1], x+wc+5)]
                candidates.append((x, roi))

    # sort by x (left to right)
    candidates = sorted(candidates, key=lambda t: t[0])
    rois = [r for _, r in candidates]
    return rois

def extract_serial_with_tesseract(img_or_path, psm=7, whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"):
    """
    Run tesseract on the whole image or ROI and return the cleaned serial string.
    psm=7 treats image as a single text line.
    """
    if isinstance(img_or_path, str):
        img = cv2.imread(img_or_path)
        if img is None:
            return ""
    else:
        img = img_or_path

    # preprocess: grayscale + threshold
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # adaptive threshold to handle lighting
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 21, 10)
    # ensure text is dark on light background for tesseract preference
    if np.sum(th == 0) > np.sum(th == 255):
        th = cv2.bitwise_not(th)

    cfg = f"--psm {psm} -c tessedit_char_whitelist={whitelist}"
    try:
        raw = pytesseract.image_to_string(th, config=cfg)
    except Exception:
        raw = ""
    clean = "".join([c for c in raw.upper() if c.isalnum()])
    return clean

# Public API
def heuristic_serial_rois(img_or_path):
    """Return list of ROI images (BGR numpy arrays) that likely contain serial text."""
    if isinstance(img_or_path, str):
        img = cv2.imread(img_or_path)
        if img is None:
            return []
    else:
        img = img_or_path
    try:
        rois = heuristic_serial_roi_from_image(img)
        return rois
    except Exception:
        return []

def extract_serial_tesseract(img_or_path):
    """
    Attempts to extract serial with tesseract by scanning candidate ROIs then original image.
    Returns the best candidate string (longest plausible alphanumeric) or empty string.
    """
    rois = heuristic_serial_rois(img_or_path)
    candidates = []
    for roi in rois:
        s = extract_serial_with_tesseract(roi)
        if len(s) >= 3:
            candidates.append(s)
    # fallback to whole image
    if not candidates:
        s = extract_serial_with_tesseract(img_or_path, psm=6)
        if len(s) >= 3:
            candidates.append(s)
    # choose longest candidate
    if candidates:
        return max(candidates, key=len)
    return ""
