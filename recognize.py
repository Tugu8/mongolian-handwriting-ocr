"""Сургасан (fine-tuned) TrOCR загвараа дуудаж гар бичмэл таних.

Загвар нь тестийн 2 хуудсыг (handwritten01, handwritten02) сургалтад
огт хараагүй - эдгээр нь зөвхөн тест.

Ажиллуулах:
  python recognize.py                 # тестийн 2 хуудас (dataset/ хэрэгтэй): мөр бүр үнэн | танилт + F1
  python recognize.py zurag.jpg ...   # дурын хуудасны зураг: мөрөөр хувааж таниад текстийг хэвлэнэ
  python recognize.py --beams 4       # арай удаан ч бага зэрэг илүү нарийвчлалтай (default 1 = хурдан)

Загварын фолдер: trocr-finetuned/best (Colab-аас татсан trocr_best.zip-ийг энд задална).
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import cv2
import pandas as pd
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from ocr_utils import DATA, ROOT, evaluate, load_labels
from segment_lines import deskew_angle, find_lines, ink_mask, rotate

sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
MODEL_DIR = ROOT / "trocr-finetuned" / "best"
TEST_PAGES = ["handwritten01", "handwritten02"]


def load_model(path=MODEL_DIR):
    if Path(path).is_absolute() and not (Path(path) / "config.json").exists():
        sys.exit(f"Загвар олдсонгүй: {path}\nColab-аас татсан trocr_best.zip-ийг энэ фолдерт задлаарай.")
    t = time.time()
    proc = TrOCRProcessor.from_pretrained(path)
    net = VisionEncoderDecoderModel.from_pretrained(path).float().eval()  # fp16-аар хадгалсан -> CPU дээр fp32
    net.generation_config.use_cache = True
    net.config.decoder.use_cache = True
    print(f"Загвар ачааллаа: {path}  ({time.time() - t:.1f} с)\n")
    return proc, net


def recognize(proc, net, images, beams=1, batch=8):
    out = []
    for i in range(0, len(images), batch):
        pv = proc(images=images[i:i + batch], return_tensors="pt").pixel_values
        with torch.no_grad():
            ids = net.generate(pv, max_length=64, num_beams=beams)
        out += [s.strip() for s in proc.batch_decode(ids, skip_special_tokens=True)]
    return out


def split_page(path):
    """Хуудсыг мөр мөрөөр хуваана (segment_lines.py-тай ижил арга)."""
    img = cv2.imread(str(path))
    if img is None:
        sys.exit(f"Зураг уншиж чадсангүй: {path}")
    mask = ink_mask(img)
    a = deskew_angle(mask)
    img, mask = rotate(img, a, (255, 255, 255)), rotate(mask, a, 0)
    boxes, pitch = find_lines(mask)
    pad, (h, w) = max(3, pitch // 8), mask.shape
    lines = []
    for x0, y0, x1, y1 in boxes:
        crop = img[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
        lines.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    return lines


def test_demo(proc, net, beams):
    """Тестийн 2 хуудас: урьдчилан хуваасан мөрүүд + гараар бичсэн үнэн текстээр үнэлнэ."""
    labels = load_labels()
    all_t, all_p = [], []
    for page in TEST_PAGES:
        g = labels[labels.page == page]
        t = time.time()
        preds = recognize(proc, net, [Image.open(DATA / p).convert("RGB") for p in g.image], beams)
        m = evaluate(g.text, preds)
        print("=" * 100)
        print(f"{page}.jpg  —  {len(g)} мөр, {time.time() - t:.1f} с  |  "
              f"тэмдэгтийн F1 = {100 * m['charF1']:.1f}%   CER = {m['CER']:.3f}   WER = {m['WER']:.3f}")
        print("=" * 100)
        print(f"{'ҮНЭН ТЕКСТ':<50} | ТАНИЛТ")
        print("-" * 100)
        for truth, pred in zip(g.text, preds):
            mark = "" if evaluate([truth], [pred])["CER"] == 0 else "  ✗"
            print(f"{truth:<50} | {pred}{mark}")
        print()
        all_t += list(g.text); all_p += preds
    m = evaluate(all_t, all_p)
    print(f"НИЙТ (2 зураг, {len(all_t)} мөр): тэмдэгтийн F1 = {100 * m['charF1']:.1f}%   "
          f"CER = {m['CER']:.3f}   WER = {m['WER']:.3f}")


def any_pages(proc, net, paths, beams):
    for path in paths:
        t = time.time()
        lines = split_page(path)
        preds = recognize(proc, net, lines, beams)
        print("=" * 80)
        print(f"{Path(path).name}  —  {len(lines)} мөр, {time.time() - t:.1f} с")
        print("=" * 80)
        print("\n".join(preds))
        print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pages", nargs="*", help="хуудасны зураг (хоосон бол тестийн 2 хуудас)")
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--model", default=str(MODEL_DIR))
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    proc, net = load_model(a.model)
    if a.pages:
        any_pages(proc, net, a.pages, a.beams)
    else:
        test_demo(proc, net, a.beams)
