"""Мөрийн зургийг бичгийн хэмжээгээр нягт тайрах (segment_lines.py-ийн дараа ажиллуулна).

Зарим мөрөнд (ялангуяа гарын үсэг, сургуулийн нэр) зүүн/баруун талд хоосон шугамтай цаас,
шугамын үлдэгдэл орсон байдаг. TrOCR зургийг 384x384 болгож шахдаг тул бичиг зургийн бага хэсгийг
эзэлбэл үсэг нь хэт жижиг болж танилт мууддаг. Энд цэвэр (images_clean) хувилбараас бэхний
баганын проекц гаргаж, шугамын нимгэн үлдэгдлийг хасаад, хамгийн их бэхтэй үргэлжилсэн
бичгийн хэсгийг олж, images/ ба images_clean/ хоёуланг ижил хүрээгээр тайрна.
Эх хувилбарууд images_full/, images_clean_full/-д хадгалагдана.
Ажиллуулах: python tight_crop.py
"""
from pathlib import Path
import shutil
import cv2
import numpy as np

DATA = Path(__file__).parent / "dataset"
# Нүдээр шалгахад эхний үг нь бэхний өнгө бараан тул буруу тайрагдсан мөр -> бүтнээр нь үлдээнэ
NO_TRIM = {"handwritten15_L11"}


def text_box(clean, orig):
    H, W = clean.shape
    ink = (clean < 170).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros_like(ink)
    # Цэнхэр бэх: B-R өндөр, саарал/хар шугам: B-R ~ 0. Цэнхэр бэхтэй мөрөнд саарал хэсгийг (шугам) хасна.
    b, r = orig[..., 0].astype(int), orig[..., 2].astype(int)
    blue = np.array([(b - r)[lab == i].mean() if st[i, 4] >= 20 else 0 for i in range(n)])
    blue_ink = n > 1 and blue[1:].max() > 12
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if blue_ink and blue[i] < 3 and a >= 20 and h < 0.55 * H:   # саарал, намхан = шугам
            continue
        if h <= max(3, 0.25 * H) and w > 2.5 * h:   # шугамын нимгэн хэвтээ үлдэгдэл
            continue
        if a < 6:                                  # толбо
            continue
        keep[lab == i] = 1
    col = keep.sum(0).astype(float)
    if col.sum() == 0:
        return None
    on = np.convolve(col, np.ones(max(3, H // 4)), mode="same") > 0
    runs, x = [], 0                                # бэхтэй үргэлжилсэн хэсгүүд
    while x < W:
        if on[x]:
            s = x
            while x < W and on[x]: x += 1
            runs.append([s, x])
        x += 1
    groups = [runs[0]]                             # үг хоорондын зайгаар (< 2.5H) нэгтгэх
    for s, e in runs[1:]:
        if s - groups[-1][1] < 2.5 * H: groups[-1][1] = e
        else: groups.append([s, e])
    # бэхний 4%-иас дээш хувийг агуулсан бүх хэсгийг авна (үг хоорондын зай том бичээчид эхний үг тасрахгүй);
    # үүнээс бага, тусгаарлагдсан жижиг хэсэг = шугамын үлдэгдэл, толбо
    big = [g for g in groups if col[g[0]:g[1]].sum() >= 0.04 * col.sum()]
    best = [min(g[0] for g in big), max(g[1] for g in big)]
    rows = np.where(keep[:, best[0]:best[1]].sum(1) > 0)[0]
    px, py = max(10, int(0.6 * H)), max(3, H // 8)   # хэвтээд илүү зай: бүдэг эхний/сүүлийн үсэг тасрахгүй
    return (max(0, best[0] - px), max(0, rows[0] - py), min(W, best[1] + px), min(H, rows[-1] + 1 + py))


def main():
    for src, bak in (("images", "images_full"), ("images_clean", "images_clean_full")):
        if not (DATA / bak).exists():
            shutil.copytree(DATA / src, DATA / bak)
    changed = 0
    for f in sorted((DATA / "images_clean_full").glob("*.jpg")):
        clean = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        orig = cv2.imread(str(DATA / "images_full" / f.name))
        box = None if f.stem in NO_TRIM else text_box(clean, orig)
        if box is None:
            x0, y0, x1, y1 = 0, 0, clean.shape[1], clean.shape[0]
        else:
            x0, y0, x1, y1 = box
        if (x1 - x0) * (y1 - y0) < 0.85 * clean.size:
            changed += 1
        cv2.imwrite(str(DATA / "images_clean" / f.name), clean[y0:y1, x0:x1])
        cv2.imwrite(str(DATA / "images" / f.name), orig[y0:y1, x0:x1])
    print("нягт тайрсан (талбай 15%+ багассан):", changed)


if __name__ == "__main__":
    main()
