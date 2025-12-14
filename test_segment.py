import cv2
from serial_extractor import heuristic_serial_rois
from prepare_serial_chars import segment_characters_from_roi

img = cv2.imread("dataset/train/100/real/100__376.jpg")

rois = heuristic_serial_rois(img)
print("ROIs found:", len(rois))

if rois:
    roi = rois[0]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    chars = segment_characters_from_roi(gray)
    print("Characters segmented:", len(chars))

    # save debug chars
    for i, c in enumerate(chars):
        cv2.imwrite(f"debug_char_{i}.png", c)
