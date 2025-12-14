# note_verifier.py
import os
from pathlib import Path
import json
import numpy as np
import cv2
import joblib
import re
from typing import Tuple, List, Dict, Any

# --- TensorFlow / Keras ---
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications import MobileNetV2

# --- Local Serial Extractor Imports ---

def extract_serial_tesseract(path): 
    """Tesseract OCR is disabled."""
    return "" 

try:
    from predict_serial import SerialPredictor
except Exception:
    SerialPredictor = None
    print("[WARN] SerialPredictor (CNN) could not be imported. Only Gemini will be available for serial.")

try:
    from serial_extractor_gemini import SerialExtractorGemini
except Exception:
    SerialExtractorGemini = None
    print("[WARN] Gemini extractor could not be imported. Serial detection will be disabled.")


# -----------------------------------------------------------
# CONFIG / PATHS
# -----------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Ensemble weights (tunable)
W_CNN_FR = 0.6
W_SVM_FR = 0.25
W_RF_FR  = 0.15

W_CNN_DEN = 0.6
W_SVM_DEN = 0.25
W_RF_DEN  = 0.15

DENOM_LABELS = ["100", "200", "500"]

SERIAL_CONF_THRESHOLD = 0.55

# -----------------------------------------------------------
# UTILS: Preprocessing and feature extraction
# -----------------------------------------------------------
def read_and_preprocess_img(path_or_array, target=(224, 224)):
    """Reads and preprocesses image for CNN models."""
    if isinstance(path_or_array, (str, Path)):
        img = cv2.imread(str(path_or_array))
    else:
        img = path_or_array

    if img is None:
        raise ValueError("Could not read image")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

def read_and_preprocess_for_mobilenet(path_or_array, target=(224,224)):
    return read_and_preprocess_img(path_or_array, target=target)

# -----------------------------------------------------------
# MODEL LOADING (global singletons)
# -----------------------------------------------------------
_MOBILENET_BASE = None
def get_mobilenet_base():
    global _MOBILENET_BASE
    if _MOBILENET_BASE is None:
        _MOBILENET_BASE = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(224,224,3))
    return _MOBILENET_BASE

def safe_load_keras_model(p: Path):
    try:
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
        model = load_model(str(p))
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'
        return model
    except Exception as e:
        print(f"[WARN] Could not load Keras model {p}: {e}")
        return None

def safe_load_joblib(p: Path):
    try:
        return joblib.load(str(p))
    except Exception as e:
        print(f"[WARN] Could not load joblib model {p}: {e}")
        return None

# Load all models (if present)
fake_real_cnn = safe_load_keras_model(MODEL_DIR / "fake_real_cnn.h5")
fake_real_svm = safe_load_joblib(MODEL_DIR / "fake_real_svm.pkl")
fake_real_rf  = safe_load_joblib(MODEL_DIR / "fake_real_rf.pkl")

denom_cnn = safe_load_keras_model(MODEL_DIR / "denom_cnn.h5")
denom_svm = safe_load_joblib(MODEL_DIR / "denom_svm.pkl")
denom_rf  = safe_load_joblib(MODEL_DIR / "denom_rf.pkl")

serial_predictor = None
if SerialPredictor is not None:
    try:
        serial_predictor = SerialPredictor()
    except Exception as e:
        print(f"[WARN] Could not init SerialPredictor: {e}")

serial_gemini = None
if SerialExtractorGemini is not None:
    try:
        serial_gemini = SerialExtractorGemini()
    except Exception as e:
        print(f"[WARN] Could not init SerialExtractorGemini: {e}")

# -----------------------------------------------------------
# FEATURE EXTRACTOR FOR SVM/RF (bottleneck features)
# -----------------------------------------------------------
def extract_mobilenet_features(path_or_array) -> np.ndarray:
    """Extracts features using a pre-trained MobileNetV2 base."""
    base = get_mobilenet_base()
    with tf.device('/cpu:0'): 
        X = read_and_preprocess_for_mobilenet(path_or_array) 
        feats = base.predict(X, verbose=0)
    return feats.reshape(-1)

# -----------------------------------------------------------
# ENSEMBLE HELPERS
# -----------------------------------------------------------
def ensemble_binary(fr_cnn_conf: float, fr_svm_pred: int, fr_rf_pred: int) -> Tuple[str, float]:
    """Combines three models for Fake/Real classification."""
    svm_score = 1.0 if int(fr_svm_pred) == 1 else 0.0
    rf_score  = 1.0 if int(fr_rf_pred) == 1 else 0.0

    final_prob = (fr_cnn_conf * W_CNN_FR) + (svm_score * W_SVM_FR) + (rf_score * W_RF_FR)
    label = "REAL" if final_prob >= 0.5 else "FAKE"
    return label, float(final_prob)

def ensemble_multiclass(denom_cnn_probs: np.ndarray, den_svm_pred: int, den_rf_pred: int) -> Tuple[str, Dict[str, Any]]:
    """Combines CNN probability vector with SVM/RF votes for Denomination."""
    final = denom_cnn_probs.astype("float32") * W_CNN_DEN 

    try:
        final[int(den_svm_pred)] += W_SVM_DEN
    except Exception:
        pass
    try:
        final[int(den_rf_pred)]  += W_RF_DEN
    except Exception:
        pass

    chosen_idx = int(np.argmax(final))
    chosen_label = DENOM_LABELS[chosen_idx] if 0 <= chosen_idx < len(DENOM_LABELS) else DENOM_LABELS[0]
    return chosen_label, {
        "final_vector": final.tolist(),
        "chosen_index": chosen_idx
    }

# -----------------------------------------------------------
# SERIAL CLEANUP & VALIDATION (UPDATED FOR STRICTER CLEANUP)
# -----------------------------------------------------------
def clean_serial_string(serial_value: str) -> str:
    """
    Cleans the raw serial string, keeping only alphanumeric characters.
    It performs aggressive filtering to remove common OCR noise.
    """
    if not serial_value:
        return ""
    
    # 1. Aggressive alphanumeric filtering and uppercasing
    clean_serial = "".join(filter(str.isalnum, serial_value)).strip().upper()
    
    # 2. Heuristic trimming: Banknote serials are typically 8-9 chars (2 letters + 6 digits + 0-1 letter)
    # If the string is excessively long (e.g., >15 characters), it's likely noise.
    if len(clean_serial) > 15:
        # Simple heuristic: prioritize the rightmost alphanumeric block of 8-9 characters
        clean_serial = clean_serial[-15:]

    return clean_serial


def validate_serial(serial_value: str) -> Tuple[bool, str]:
    """
    Checks if the cleaned serial number adheres to basic format rules.
    """
    # NOTE: The serial_value passed here is the *cleaned* version.
    if not serial_value:
        return False, "Serial empty"
    
    is_all_zeros = serial_value.replace("0", "") == ""
    is_all_ones = serial_value.replace("1", "") == "" 

    if is_all_zeros:
        return False, "Serial all zeros"
    if is_all_ones:
        return False, "Serial all ones"

    # We allow lengths up to 10 here for slight model error tolerance before the regex check.
    if not (7 <= len(serial_value) <= 10):
        pass # Will rely on FAILED_REGEX_SUPPRESSIBLE or other error

    # Standard format: [1-2 Letters][6 Digits][0-1 Letter]
    STRICT_PATTERN = re.compile(r"^[A-Z]{1,2}\d{6}[A-Z]?$")
    if not STRICT_PATTERN.match(serial_value):
        # Special reason for errors that can be suppressed by strong ensemble vote
        return False, "FAILED_REGEX_SUPPRESSIBLE"
        
    return True, "OK"

# -----------------------------------------------------------
# MAIN VERIFIER CLASS (public)
# -----------------------------------------------------------
class NoteVerifier:
    def __init__(self):
        self.fake_real_cnn = fake_real_cnn
        self.fake_real_svm = fake_real_svm
        self.fake_real_rf  = fake_real_rf

        self.denom_cnn = denom_cnn
        self.denom_svm = denom_svm
        self.denom_rf  = denom_rf

        self.serial_predictor = serial_predictor
        self.serial_gemini = serial_gemini

    def verify(self, img_path: str) -> Dict[str, Any]:
        """
        Run the full verification pipeline and return structured JSON.
        """
        # 1) Preprocess and feature extraction
        try:
            X = read_and_preprocess_for_mobilenet(img_path, target=(224,224))
            feats = extract_mobilenet_features(img_path) 
        except Exception as e:
            raise ValueError(f"Image preprocessing or feature extraction failed: {e}")

        # 2) Denomination prediction
        den_cnn_probs = np.zeros(len(DENOM_LABELS), dtype="float32")
        den_cnn_pred_idx = 0
        den_cnn_conf = 0.0
        
        if self.denom_cnn is not None:
            try:
                den_cnn_probs = self.denom_cnn.predict(X, verbose=0)[0]
                den_cnn_pred_idx = int(np.argmax(den_cnn_probs))
                den_cnn_conf = float(np.max(den_cnn_probs))
            except Exception as e:
                print(f"[WARN] denom_cnn predict failed: {e}")

        den_svm_pred = den_cnn_pred_idx
        if self.denom_svm is not None:
            try:
                den_svm_pred = int(self.denom_svm.predict([feats])[0])
            except Exception: pass
        if self.denom_rf is not None:
            try:
                den_rf_pred = int(self.denom_rf.predict([feats])[0])
            except Exception: pass
        
        if den_svm_pred is None: den_svm_pred = den_cnn_pred_idx
        if den_rf_pred is None: den_rf_pred = den_cnn_pred_idx

        denom_label, denom_meta = ensemble_multiclass(den_cnn_probs, den_svm_pred, den_rf_pred)

        # 3) Fake vs Real
        fr_cnn_prob = 0.0
        fr_cnn_pred = 0
        if self.fake_real_cnn is not None:
            try:
                fr_cnn_prob = float(self.fake_real_cnn.predict(X, verbose=0)[0][0])
                fr_cnn_pred = 1 if fr_cnn_prob >= 0.5 else 0
            except Exception as e:
                print(f"[WARN] fake_real_cnn predict failed: {e}")

        fr_svm_pred = fr_cnn_pred
        if self.fake_real_svm is not None:
            try:
                fr_svm_pred = int(self.fake_real_svm.predict([feats])[0])
            except Exception: pass
        if self.fake_real_rf is not None:
            try:
                fr_rf_pred = int(self.fake_real_rf.predict([feats])[0])
            except Exception: pass

        if fr_svm_pred is None: fr_svm_pred = fr_cnn_pred
        if fr_rf_pred is None: fr_rf_pred = fr_cnn_pred

        fr_label, fr_conf = ensemble_binary(fr_cnn_prob, fr_svm_pred, fr_rf_pred)

        # 4) Serial extraction (Custom CNN -> Gemini)
        cnn_serial_raw = ""
        gemini_serial_raw = ""
        avg_conf = 0.0
        serial_method = None
        char_confidences: List[float] = []

        # Attempt 1: Custom CNN
        if self.serial_predictor is not None:
            try:
                cnn_res = self.serial_predictor.predict_from_image(img_path, confidence_threshold=SERIAL_CONF_THRESHOLD)
                cnn_serial_raw = cnn_res.get("serial", "") or ""
                cnn_avg_conf = float(cnn_res.get("avg_conf", 0.0) or 0.0)
                if cnn_avg_conf >= SERIAL_CONF_THRESHOLD:
                     avg_conf = cnn_avg_conf
                     serial_method = cnn_res.get("status", "cnn")
                     char_confidences = cnn_res.get("confidences", []) or []
            except Exception as e:
                print(f"[DEBUG] serial_predictor failure: {e}")

        # Attempt 2: Gemini API
        if self.serial_gemini is not None:
            try:
                img_cv = cv2.imread(img_path)
                gemini_res = self.serial_gemini.extract_serial(img_cv)
                if gemini_res:
                    gemini_serial_raw = gemini_res
                    # Gemini is generally high confidence, assign a high fixed value
                    if not serial_method or avg_conf < 0.9:
                        avg_conf = 0.98 
                        serial_method = "gemini"
            except Exception as e:
                print(f"[DEBUG] gemini extraction error: {e}")
        
        # Select Best Guess (Prioritize Gemini if available, then CNN, then longest plausible)
        cnn_cleaned = clean_serial_string(cnn_serial_raw)
        gemini_cleaned = clean_serial_string(gemini_serial_raw)
        
        serial_value = ""

        if gemini_cleaned and len(gemini_cleaned) >= 7:
            serial_value = gemini_cleaned
        elif cnn_cleaned and len(cnn_cleaned) >= 7:
            serial_value = cnn_cleaned
        # Fallback to the longest plausible string if neither hit the 7-char mark
        elif len(cnn_cleaned) > len(gemini_cleaned) and len(cnn_cleaned) >= 5:
             serial_value = cnn_cleaned
        elif len(gemini_cleaned) >= 5:
             serial_value = gemini_cleaned
        
        # Final serial validate
        serial_ok, serial_reason = validate_serial(serial_value)

        # 5) Final verdict composition
        reasons = []
        
        is_serial_plausible = (serial_reason != "Serial all zeros") and (serial_reason != "Serial all ones") and (serial_value != "")
        is_ensemble_strong = fr_conf >= 0.5
        
        final_status = "REAL" 
        
        if fr_label == "FAKE":
            final_status = "FAKE"
            reasons.append("Fake/Real model indicates fake")
        
        elif not serial_value:
            final_status = "UNVERIFIED"
            reasons.append("Serial number could not be detected.")
            
        elif not serial_ok:
            if serial_reason == "FAILED_REGEX_SUPPRESSIBLE" and is_ensemble_strong and is_serial_plausible:
                # OVERRIDE: Suppress FAILED_REGEX error and mark as REAL.
                pass 
            
            elif serial_reason == "FAILED_REGEX_SUPPRESSIBLE":
                final_status = "FAKE"
                reasons.append("Serial Validation Failed: Serial format invalid (FAILED REGEX).")

            elif serial_reason != "OK":
                final_status = "FAKE"
                reasons.append(f"Serial Validation Failed: {serial_reason}")

        # Final confidence calculation
        final_conf = float( (fr_conf * 0.7) + (avg_conf * 0.3) )

        # Format serial number output for display
        formatted_serial_value = serial_value
        if len(serial_value) >= 3:
            # Insert space after the second character
            formatted_serial_value = serial_value[:2] + ' ' + serial_value[2:]

        # 6) Construct JSON response
        def safe_label_from_idx(idx):
            try:
                return DENOM_LABELS[int(idx)]
            except Exception:
                return DENOM_LABELS[0]

        response = {
            "denomination": {
                "pred": denom_label,
                "cnn_pred": safe_label_from_idx(den_cnn_pred_idx),
                "cnn_conf": den_cnn_conf,
                "svm_pred": safe_label_from_idx(den_svm_pred),
                "rf_pred": safe_label_from_idx(den_rf_pred),
                "ensemble_pred": denom_label,
                "meta": denom_meta
            },
            "fake_real": {
                "pred": fr_label,
                "cnn_pred": "REAL" if fr_cnn_pred==1 else "FAKE",
                "cnn_conf": float(fr_cnn_prob),
                "svm_pred": "REAL" if int(fr_svm_pred)==1 else "FAKE",
                "rf_pred": "REAL" if int(fr_rf_pred)==1 else "FAKE",
                "ensemble_pred": fr_label,
                "ensemble_conf": float(fr_conf)
            },
            "serial_number": {
                "value": formatted_serial_value,
                "raw_value": serial_value,
                "method": serial_method or "none",
                "char_confidences": char_confidences,
                "avg_conf": avg_conf
            },
            "final_verdict": {
                "status": final_status,
                "confidence": final_conf,
                "reasons": reasons
            }
        }

        return response