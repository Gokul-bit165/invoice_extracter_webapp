import streamlit as st
from PIL import Image
import pandas as pd
import io
import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel
from paddleocr import PaddleOCR
import numpy as np
import ollama
import json
import cv2  # For image preprocessing
from typing import List, Dict, Any

# --- App Configuration ---
st.set_page_config(layout="wide")
st.title("📄 Invoice Data Extractor")

# --------------------------------------------------------------------------
#  1. MODEL LOADING (Cached for performance)
# --------------------------------------------------------------------------

@st.cache_resource
def load_models():
    """Loads and caches all ML models for the application."""
    st.write("Cache miss: Loading AI models for the first time...")
    try:
        # FIX: The 'show_log=False' argument, which caused the crash, has been removed.
        ocr_model = PaddleOCR(use_textline_orientation=True, lang="en")
        st.success("PaddleOCR model loaded successfully.")
        return ocr_model
    except Exception as e:
        st.error(f"Fatal error loading PaddleOCR model: {e}")
        return None

ocr = load_models()

# --------------------------------------------------------------------------
#  2. HELPER FUNCTIONS (Preprocessing, OCR, Text Structuring)
# --------------------------------------------------------------------------

def preprocess_image(pil_image: Image.Image) -> Image.Image:
    """Converts image to a clean, black-and-white format using Otsu's Binarization."""
    open_cv_image = np.array(pil_image)
    gray = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2GRAY)
    _, binary_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    three_channel_img = cv2.cvtColor(binary_img, cv2.COLOR_GRAY2BGR)
    return Image.fromarray(three_channel_img)

def run_ocr(ocr_model, pil_image: Image.Image) -> List[Dict[str, Any]]:
    """Runs PaddleOCR on the image and returns structured text items with coordinates."""
    items = []
    if not ocr_model:
        st.error("OCR model is not loaded. Cannot process image.")
        return items
        
    img_array = np.array(pil_image)
    result = ocr_model.ocr(img_array)
    
    if not result or not result[0]:
        return items
        
    for entry in result[0]:
        try:
            box, txt_conf = entry[0], entry[1]
            text, _ = txt_conf
            items.append({"text": str(text).strip(), "y": box[0][1], "x": box[0][0]})
        except (TypeError, IndexError):
            continue
    return items

def get_text_in_reading_order(ocr_items: List[Dict[str, Any]]) -> List[str]:
    """Sorts text items by Y then X coordinate and returns a clean list of text lines."""
    if not ocr_items:
        return []
        
    sorted_items = sorted(ocr_items, key=lambda item: (item.get('y', 0), item.get('x', 0)))
    
    final_lines = []
    seen_texts = set()
    for item in sorted_items:
        txt = item.get("text", "").strip()
        if txt and txt not in seen_texts:
            final_lines.append(txt)
            seen_texts.add(txt)
            
    return final_lines

def extract_structured_data_with_llm(text_lines: List[str]):
    """Uses a strict prompt with Llama 3 to extract structured data from text."""
    full_text = "\n".join(text_lines)
    prompt = f"""
    You are an expert data extraction API. Your job is to extract structured information from the provided invoice text.
    **Rules:**
    1.  Follow the JSON schema precisely.
    2.  Extract the information directly from the text.
    3.  **Crucially, if you cannot find a value for any field in the text, you MUST use an empty string `""` or `null`. Do not invent or guess data.**
    **JSON Schema:** {{"vendor_name": "string", "vendor_gstin": "string", "invoice_number": "string", "invoice_date": "string", "customer_name": "string", "total_amount": "float", "bank_name": "string", "account_number": "string", "ifsc_code": "string", "items": [{{"description": "string", "hsn_code": "string", "quantity": "float", "rate": "float", "amount": "float"}}]}}
    **Invoice Text to Analyze:** --- {full_text} ---
    Now, provide the extracted data in a single JSON object.
    """
    try:
        response = ollama.chat(model="llama3", messages=[{'role': 'user', 'content': prompt}], format="json")
        return json.loads(response['message']['content'])
    except Exception as e:
        st.error(f"Failed to parse data with Llama 3. Is your Ollama server running? Error: {e}")
        return None

# --------------------------------------------------------------------------
#  3. STREAMLIT APP UI AND WORKFLOW
# --------------------------------------------------------------------------

uploaded_file = st.file_uploader("Upload an invoice image...", type=["png", "jpg", "jpeg"])

if uploaded_file and ocr:
    original_pil_image = Image.open(uploaded_file).convert("RGB")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Original Image")
        st.image(original_pil_image, caption="Uploaded Invoice", use_container_width=True)

    with col2:
        st.subheader("2. Preprocessed Image")
        processed_pil_image = preprocess_image(original_pil_image)
        st.image(processed_pil_image, caption="Cleaned Image for OCR", use_container_width=True)

    with st.spinner("🔍 Running OCR and sorting text..."):
        ocr_items = run_ocr(ocr, processed_pil_image)
        all_text_lines = get_text_in_reading_order(ocr_items)

    with st.expander("🔬 View Raw Extracted Text (in reading order)"):
        st.text("\n".join(all_text_lines))
    
    if all_text_lines:
        with st.spinner("🤖 Structuring data with Llama 3..."):
            structured_data = extract_structured_data_with_llm(all_text_lines)

        if structured_data:
            st.success("Data extracted successfully!")
            try:
                summary_data = {k: v for k, v in structured_data.items() if k != 'items'}
                summary_df = pd.DataFrame([summary_data])
                
                items_list = structured_data.get("items", [])
                items_df = pd.DataFrame(items_list) if items_list else pd.DataFrame()

                st.subheader("✅ Invoice Summary")
                st.dataframe(summary_df)
                st.subheader("🧾 Invoice Items")
                st.dataframe(items_df)

                if not items_df.empty:
                    flat_df = items_df.copy()
                    for col, value in summary_data.items():
                        flat_df[col] = value
                    st.download_button(
                        label="📥 Download as CSV",
                        data=flat_df.to_csv(index=False).encode('utf-8'),
                        file_name="invoice_data.csv",
                        mime="text/csv",
                    )
            except Exception as e:
                st.error(f"Error creating DataFrames from the LLM response: {e}")
                st.json(structured_data)
    else:
        st.warning("OCR process finished, but no text was found on the image. The image may be blank or of poor quality.")