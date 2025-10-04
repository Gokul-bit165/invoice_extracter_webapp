"""
Minimal script to extract raw text from an invoice image using DONuT (Donut) + PaddleOCR.
Saves and prints text in reading order.
"""
import sys
import json
from typing import List, Dict, Any
from PIL import Image
import numpy as np

try:
    import torch
    from transformers import DonutProcessor, VisionEncoderDecoderModel
    from paddleocr import PaddleOCR
except Exception as e:
    print("Missing dependency:", e)
    print("Install required packages: torch transformers paddleocr pillow numpy")
    sys.exit(1)


def load_donut_model(name: str = "naver-clova-ix/donut-base-finetuned-cord-v2"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        processor = DonutProcessor.from_pretrained(name)
        model = VisionEncoderDecoderModel.from_pretrained(name)
        model.to(device)
    except Exception as e:
        raise RuntimeError(f"Failed to load Donut model '{name}': {e}")
    return processor, model, device


def run_donut(processor, model, device, pil_image: Image.Image) -> str:
    # Small safety: downscale extremely large images to avoid huge tensors that can trigger CUDA/device asserts
    max_dim = 1024
    w, h = pil_image.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        pil_to_process = pil_image.resize(new_size, Image.LANCZOS)
    else:
        pil_to_process = pil_image

    def _decode_from_image(img, run_on_device):
        pixel_values = processor(img, return_tensors="pt").pixel_values
        # Move pixel_values to the same device as model parameters to avoid dtype/device mismatch
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")
        pixel_values = pixel_values.to(model_device)
        with torch.no_grad():
            gen = model.generate(pixel_values, max_length=1024)
        return processor.batch_decode(gen, skip_special_tokens=True)[0]

    try:
        decoded = _decode_from_image(pil_to_process, device)
    except RuntimeError as e:
        err_str = str(e).lower()
        # If a CUDA/device-side assertion occurs, retry on CPU
        if device and device.startswith("cuda") and ("cuda" in err_str or "device-side" in err_str or "assert" in err_str):
            print("Donut CUDA error detected; retrying inference on CPU. Error:", e)
            # Try to move model to CPU. If any parameters still live on CUDA (some HF loaders may pin parts),
            # reload the model explicitly on CPU to guarantee no CUDA tensors remain.
            try:
                model.to("cpu")
            except Exception:
                pass
            # Clear CUDA cache to avoid leftover memory/state
            try:
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            # If some parameters are still on CUDA, reload model on CPU using its config name when possible
            try:
                still_cuda = any(getattr(p, 'device', torch.device('cpu')).type != 'cpu' for p in model.parameters())
            except Exception:
                still_cuda = False
            if still_cuda:
                name = getattr(getattr(model, 'config', None), '_name_or_path', None) or getattr(getattr(model, 'config', None), 'name_or_path', None)
                if name:
                    print("Reloading Donut model on CPU to ensure no CUDA tensors remain...")
                    try:
                        del model
                        import gc as _gc
                        _gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        model = VisionEncoderDecoderModel.from_pretrained(name).to("cpu")
                        # processor can be re-used; it is CPU-side only
                    except Exception:
                        pass
            try:
                decoded = _decode_from_image(pil_to_process, "cpu")
            except Exception as e2:
                raise RuntimeError(f"Donut inference failed on CPU after CUDA error: {e2}") from e2
        else:
            raise

    try:
        parsed = json.loads(decoded)
        collected = []
        def collect_strings(obj):
            if isinstance(obj, str):
                collected.append(obj.strip())
            elif isinstance(obj, dict):
                for v in obj.values():
                    collect_strings(v)
            elif isinstance(obj, list):
                for it in obj:
                    collect_strings(it)
        collect_strings(parsed)
        if collected:
            return "\n".join([s for s in collected if s])
    except Exception:
        pass
    return decoded.strip()


def load_paddleocr(lang: str = "en"):
    try:
        ocr = PaddleOCR(use_textline_orientation=True, lang=lang)
    except TypeError:
        ocr = PaddleOCR(lang=lang)
    return ocr


def parse_paddle_result(result) -> List[Dict[str, Any]]:
    items = []
    if result is None:
        return items
    if isinstance(result, dict):
        rec_texts = result.get("rec_texts", []) or []
        rec_scores = result.get("rec_scores", []) or []
        rec_polys = result.get("rec_polys", []) or []
        for i, txt in enumerate(rec_texts):
            conf = float(rec_scores[i]) if i < len(rec_scores) else 0.0
            poly = rec_polys[i] if i < len(rec_polys) else None
            box = [[float(p[0]), float(p[1])] for p in poly] if poly is not None else []
            xs = [p[0] for p in box] if box else [0]
            ys = [p[1] for p in box] if box else [0]
            items.append({"text": str(txt).strip(), "confidence": conf, "box": box, "x": min(xs), "y": min(ys)})
        return items
    if isinstance(result, list):
        if len(result) == 1 and isinstance(result[0], dict) and "rec_texts" in result[0]:
            return parse_paddle_result(result[0])
        for entry in result:
            try:
                if isinstance(entry, list) and len(entry) >= 2:
                    box = entry[0]
                    txt_conf = entry[1]
                    if isinstance(txt_conf, (list, tuple)) and len(txt_conf) >= 2:
                        text, conf = txt_conf[0], float(txt_conf[1])
                    else:
                        text, conf = str(txt_conf), 0.0
                    boxf = [[float(p[0]), float(p[1])] for p in box] if box else []
                    xs = [p[0] for p in boxf] if boxf else [0]
                    ys = [p[1] for p in boxf] if boxf else [0]
                    items.append({"text": str(text).strip(), "confidence": conf, "box": boxf, "x": min(xs), "y": min(ys)})
            except Exception:
                continue
    return items


def run_paddleocr(ocr, pil_image: Image.Image) -> List[Dict[str, Any]]:
    img = np.array(pil_image)
    try:
        res = ocr.ocr(img)
    except TypeError:
        res = ocr.predict(img)
    parsed = parse_paddle_result(res)
    return parsed


def sort_reading_order(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for it in items:
        it["y"] = float(it.get("y", 0.0))
        it["x"] = float(it.get("x", 0.0))
    items_sorted = sorted(items, key=lambda d: (d["y"], d["x"]))
    grouped = []
    row_tol = 10.0
    current_row = []
    current_y = None
    for it in items_sorted:
        if current_y is None:
            current_y = it["y"]
            current_row = [it]
        elif abs(it["y"] - current_y) <= row_tol:
            current_row.append(it)
            current_y = (current_y + it["y"]) / 2.0
        else:
            current_row_sorted = sorted(current_row, key=lambda d: d["x"])
            grouped.extend(current_row_sorted)
            current_row = [it]
            current_y = it["y"]
    if current_row:
        current_row_sorted = sorted(current_row, key=lambda d: d["x"])
        grouped.extend(current_row_sorted)
    return grouped


def merge_and_print(donut_text: str, paddle_items: List[Dict[str, Any]]):
    paddle_sorted = sort_reading_order(paddle_items)
    printed = set()
    for it in paddle_sorted:
        txt = it.get("text", "").strip()
        if not txt:
            continue
        key = txt.lower()
        if key in printed:
            continue
        print(txt)
        printed.add(key)
    if donut_text:
        donut_lines = [ln.strip() for ln in donut_text.splitlines() if ln.strip()]
        for ln in donut_lines:
            low = ln.lower()
            is_dup = False
            for p in printed:
                if p in low or low in p:
                    is_dup = True
                    break
            if not is_dup:
                print(ln)


def main(argv):
    if len(argv) < 2:
        print("Usage: python extract_raw_text.py path/to/invoice.jpg")
        return 1
    path = argv[1]
    try:
        pil = Image.open(path).convert("RGB")
    except Exception as e:
        print("Failed to open image:", e)
        return 2
    try:
        processor, model, device = load_donut_model()
    except Exception as e:
        print("Donut load error:", e)
        processor = model = device = None
    try:
        ocr = load_paddleocr()
    except Exception as e:
        print("PaddleOCR load error:", e)
        ocr = None
    paddle_items = []
    if ocr is not None:
        try:
            paddle_items = run_paddleocr(ocr, pil)
        except Exception as e:
            print("PaddleOCR runtime error:", e)
    donut_text = ""
    if processor is not None and model is not None:
        try:
            donut_text = run_donut(processor, model, device, pil)
        except Exception as e:
            print("Donut runtime error:", e)
            donut_text = ""
    merge_and_print(donut_text, paddle_items)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
