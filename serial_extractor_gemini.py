# serial_extractor_gemini.py
import cv2
import numpy as np
from PIL import Image
from typing import Optional
import json
import os
from dotenv import load_dotenv 

try:
    from google import genai
    from google.genai import types
    from google.genai.errors import APIError
    HAVE_GEMINI = True
    load_dotenv() 
except ImportError:
    HAVE_GEMINI = False
    print("[WARN] Google GenAI library not found. Gemini serial detection is disabled.")

class SerialExtractorGemini:
    """Uses Gemini Vision for serial number extraction."""

    def __init__(self):
        self.client = None
        if HAVE_GEMINI:
            try:
                self.client = genai.Client()
            except Exception as e:
                print(f"❌ Gemini Client Error: Failed to initialize. Error: {e}")
                self.client = None

    def _convert_cv_to_pil(self, img: np.ndarray) -> Image.Image:
        """Converts OpenCV (BGR) image array to PIL Image object."""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img_rgb)

    def extract_serial(self, img_bgr: np.ndarray) -> Optional[str]:
        if self.client is None: 
            return None
            
        try:
            pil_image = self._convert_cv_to_pil(img_bgr)
        except Exception: 
            return None

        # Enhanced prompt to focus only on the required serial format
        detection_prompt = """
You are an expert OCR specialist for financial documents. Analyze the attached image of the banknote.
1. **STRICTLY LOCATE** the serial number printed on the note, typically in the format of 1-2 letters followed by 6 digits (e.g., '7AA 123456').
2. **EXTRACT ONLY** the alphanumeric serial number string.
3. Return the extracted serial number ONLY in the specified JSON format.
"""
        contents = [detection_prompt, pil_image]

        try:
            response = self.client.models.generate_content(
                model='gemini-2.5-flash',
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema={
                        "type": "object",
                        "properties": {"serial_number": {"type": "string"}},
                        "required": ["serial_number"]
                    },
                    temperature=0.0
                )
            )
            
            json_output = json.loads(response.text)
            serial = json_output.get("serial_number", "").strip().upper()
            
            # Simple cleanup: remove spaces and non-alphanumeric chars for consistency
            clean_serial = "".join(filter(str.isalnum, serial))
            
            return clean_serial if len(clean_serial) >= 7 else None

        except APIError as e:
            print(f"[DEBUG] Gemini API Error: {e}")
            return None
        except json.JSONDecodeError:
            return None
        except Exception as e:
            print(f"[DEBUG] Gemini Unknown Error: {e}")
            return None