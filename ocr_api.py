# ocr_api.py
import uvicorn
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import io
from typing import List, Dict, Any
import numpy as np
import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel
from paddleocr import PaddleOCR
import cv2 # <-- 1. IMPORT CV2

# --- Initialize FastAPI App ---
app = FastAPI(title="Invoice OCR API")

# --- Load Models ONCE on Startup ---
print("Loading AI models...")
try:
    PADDLE_OCR = PaddleOCR(use_textline_orientation=True, lang="en")
    print("PaddleOCR model loaded.")
except Exception as e:
    print(f"Could not load PaddleOCR model: {e}")
    PADDLE_OCR = None

# --- Helper Functions ---

# --- 2. ADD THE PREPROCESSING FUNCTION BACK IN ---
def preprocess_image(pil_image: Image.Image) -> Image.Image:
    """
    Preprocesses the image using Otsu's Binarization for robust text separation.
    """
    open_cv_image = np.array(pil_image)
    gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
    _, binary_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    three_channel_img = cv2.cvtColor(binary_img, cv2.COLOR_GRAY2BGR)
    return Image.fromarray(three_channel_img)

def run_paddleocr(pil_image: Image.Image) -> List[Dict[str, Any]]:
    if not PADDLE_OCR: return []
    img_array = np.array(pil_image)
    result = PADDLE_OCR.ocr(img_array)
    
    items = []
    if not result or not result[0]: return items
    for entry in result[0]:
        try:
            box, txt_conf = entry[0], entry[1]
            text, conf = txt_conf[0], float(txt_conf[1])
            items.append({"text": str(text).strip()})
        except Exception: continue
    return items

# --- API Endpoint ---
@app.post("/extract_text/")
async def extract_text_from_image(file: UploadFile = File(...)):
    if not PADDLE_OCR:
        return {"status": "error", "message": "OCR model is not loaded."}
    try:
        contents = await file.read()
        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # --- 3. CALL THE PREPROCESSING FUNCTION ---
        processed_image = preprocess_image(pil_image)
        
        # Run OCR on the clean, preprocessed image
        paddle_items = run_paddleocr(processed_image)
        
        raw_text_lines = [item.get("text", "") for item in paddle_items if item.get("text")]
        raw_text = "\n".join(raw_text_lines)
        
        if not raw_text:
             return {"status": "error", "message": "OCR process finished, but no text was found."}

        return {"status": "success", "raw_text": raw_text}
    except Exception as e:
        return {"status": "error", "message": f"An unexpected error occurred: {e}"}

@app.get("/")
def read_root():
    return {"message": "OCR API is running. POST an image to /extract_text/"}