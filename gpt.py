from transformers import DonutProcessor, VisionEncoderDecoderModel
from paddleocr import PaddleOCR
from PIL import Image
import torch

# -----------------------------
# 1️⃣ Load models
# -----------------------------
# DONuT for structured/printed text and layout
processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-docvqa")
donut_model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-docvqa")

# PaddleOCR for handwritten + printed text
ocr = PaddleOCR(lang='en', rec_model_dir='en_ppocrv4_handwrite')  # works for both printed & handwritten

# -----------------------------
# 2️⃣ Load invoice image
# -----------------------------
image_path = "sample1.jpg"  # replace with your invoice
image = Image.open(image_path).convert("RGB")

# -----------------------------
# 3️⃣ Run DONuT for layout/printed text
# -----------------------------
pixel_values = processor(image, return_tensors="pt").pixel_values
task_prompt = "<s_docvqa><s_question>Extract all text</s_question><s_answer>"
outputs = donut_model.generate(pixel_values, max_length=512)
donut_text = processor.batch_decode(outputs, skip_special_tokens=True)[0]

# -----------------------------
# 4️⃣ Run PaddleOCR for handwritten text
# -----------------------------
paddle_result = ocr.ocr(image_path)
paddle_text = [line[1][0] for block in paddle_result for line in block]

# -----------------------------
# 5️⃣ Combine results
# -----------------------------
combined_text = donut_text + "\n" + "\n".join(paddle_text)

# -----------------------------
# 6️⃣ Print and save to file
# -----------------------------
print("\n--- Combined OCR Output ---\n")
print(combined_text)

with open("invoice_output.txt", "w", encoding="utf-8") as f:
    f.write(combined_text)

print("\n✅ Extracted text saved to 'invoice_output.txt'")
