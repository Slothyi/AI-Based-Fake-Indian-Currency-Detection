
import cv2, os, numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import joblib

class DenominationClassifier:
    def __init__(self, image_size=(128,128)):
        self.image_size = image_size
        self.cnn = None
        self.svm = None
        self.rf = None
        model_dir = os.path.join(os.path.dirname(__file__), "models")
        os.makedirs(model_dir, exist_ok=True)
        try:
            import joblib
            self.svm = joblib.load(os.path.join(model_dir, "denom_svm.pkl"))
        except Exception:
            self.svm = None
        try:
            self.rf = joblib.load(os.path.join(model_dir, "denom_rf.pkl"))
        except Exception:
            self.rf = None

    def predict(self, img):
        img_resized = cv2.resize(img, self.image_size)
        preds = []
        if self.svm is not None:
            try:
                flat = img_resized.reshape(1, -1)
                preds.append(int(self.svm.predict(flat)[0]))
            except Exception:
                pass
        if self.rf is not None:
            try:
                flat = img_resized.reshape(1, -1)
                preds.append(int(self.rf.predict(flat)[0]))
            except Exception:
                pass
        if not preds:
            return "100"
        vote = max(set(preds), key=preds.count)
        mapping = {0:"100", 1:"200", 2:"500"}
        return mapping.get(vote, "100")
