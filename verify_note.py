
import cv2, os
from serial_detector import SerialNumberDetector
from denomination_model import DenominationClassifier

class NoteVerifier:
    def __init__(self):
        self.serial = SerialNumberDetector()
        self.denom = DenominationClassifier()

    def verify(self, img_path):
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError("Could not read uploaded image")
        serial = self.serial.read_serial(img)
        if not serial or len(serial) < 3:
            return {"status":"UNVERIFIED", "reason":"Serial number not detected or too short", "serial": serial}
        if all(ch == "0" for ch in serial):
            return {"status":"FAKE", "reason":"Serial number all zeros", "serial": serial}
        denom = self.denom.predict(img)
        return {"status":"REAL", "serial": serial, "denomination": denom}
