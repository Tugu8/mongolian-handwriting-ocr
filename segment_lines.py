"""Хуудасны зургийг мөр мөрөөр нь хуваах.

1. Цэнхэр бэхийг HSV өнгөөр ялгана (саарал/ягаан шугам, торлог цаас арилна).
2. Бэхний маскийг хэвтээ чиглэлд өргөн цөмөөр тэлж (dilate) үгсийг нэг мөр
   болгон нийлүүлнэ. Хазгай мөр, доош ороосон үг ч тусдаа хэсэг болж гарна.
3. Хэт өндөр (2 мөр наалдсан) хэсгийг хэвтээ проекцын хамгийн бага цэгээр хуваана.
4. Мөр бүрийг хоёр хувилбараар хадгална:
     images/        - эх зургаас тэгш өнцөгтөөр тайрсан
     images_clean/  - зөвхөн тухайн мөрийн бэх, цагаан дэвсгэр дээр
Ажиллуулах: python segment_lines.py
"""
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import find_peaks

ROOT = Path(__file__).parent / "dataset"
PAGES = ROOT / "pages"
OUT = ROOT / "images"
OUT_CLEAN = ROOT / "images_clean"
DEBUG = ROOT / "debug"

# 07-р хуудсанд урт мөр бүр дараагийн мөрөнд ороосон тул автокорреляц
# "мөр + ороосон үг" хосын давтамжийг (2 дахин том) олдог. Гараар зааж өгнө.
PITCH_OVERRIDE = {"handwritten07": 40}


def remove_ruling(mask, length):
    """Цаасны хэвтээ/босоо шугамыг (урт нарийн зураас) маскаас хасна."""
    h = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)))
    v = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)))
    return cv2.subtract(mask, cv2.dilate(h | v, np.ones((3, 1), np.uint8)))


def ink_mask(img):
    """Бэхний маск (255 = бэх). Хоёр шинжийг нэгтгэнэ:
      1) цэнхэршил B - R (Otsu) - цэнхэр бэх, саарал/ягаан шугам орохгүй;
      2) харанхуйлал - орчноосоо бараан пиксел (adaptive threshold),
         бүдэг саарал-цэнхэр бэхтэй зурагт хэрэгтэй. Ягаан (R > B) хасна."""
    b, g, r = cv2.split(img.astype(np.int16))
    blue = cv2.GaussianBlur(np.clip(b - r, 0, 255).astype(np.uint8), (3, 3), 0)
    t, _ = cv2.threshold(blue, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m_blue = ((blue > max(t, 25)) * 255).astype(np.uint8)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m_dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 25, 18)
    m_dark[(r - b) > 10] = 0
    length = max(40, img.shape[1] // 8)
    mask = remove_ruling(m_blue | m_dark, length)

    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.isin(lab, np.where(st[:, cv2.CC_STAT_AREA] >= 8)[0][1:])  # толбо арилгах
    return (keep * 255).astype(np.uint8)


def line_pitch(mask):
    """Мөр хоорондын зай (px) - хэвтээ проекцын автокорреляциас.
    Бусад бүх хэмжээг (тэлэх цөм, хуваах босго) үүнээс тооцно."""
    prof = (mask > 0).sum(axis=1).astype(float)
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    s = prof - prof.mean()
    ac = np.correlate(s, s, mode="full")[len(s) - 1:]
    lo = 10
    seg = ac[lo:len(s) // 4]
    peaks, _ = find_peaks(seg)
    good = [q for q in peaks if seg[q] > 0.6 * seg.max()]  # эхний хүчтэй оргил
    return lo + int(good[0] if good else np.argmax(seg))


def deskew_angle(mask):
    """Хэвтээ проекцын "хурц" байдлыг (дисперс) хамгийн их болгох өнцөг.
    Мөрүүд яг хэвтээ болоход проекц хамгийн тод оргилтой болдог."""
    h, w = mask.shape
    best, best_a = -1, 0.0
    for a in np.arange(-10, 10.01, 0.5):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        rot = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST)
        score = np.var((rot > 0).sum(axis=1))
        if score > best:
            best, best_a = score, a
    return best_a


def rotate(img, angle, border):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    flags = cv2.INTER_NEAREST if img.ndim == 2 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, (w, h), flags=flags, borderValue=border)


def find_lines(mask, pitch=None):
    """Проекцын оргил бүрийг нэг мөр гэж үзэж, хоёр оргилын хоорондох хамгийн
    бага цэгээр хуваана. Буцаах: [(x0, y0, x1, y1), ...], мөр хоорондын зай."""
    pitch = pitch or line_pitch(mask)
    prof = (mask > 0).sum(axis=1).astype(float)
    smooth = np.convolve(prof, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(smooth, distance=max(8, int(0.55 * pitch)),
                          prominence=0.08 * smooth.max())
    if len(peaks) == 0:
        return [], pitch
    cuts = [max(0, peaks[0] - pitch // 2)]
    cuts += [a + int(np.argmin(smooth[a:b])) for a, b in zip(peaks[:-1], peaks[1:])]
    cuts.append(min(len(smooth), peaks[-1] + pitch // 2))

    lines = []
    for y0, y1 in zip(cuts[:-1], cuts[1:]):
        band = mask[y0:y1]
        if (band > 0).sum() < pitch * pitch // 2:
            continue  # хоосон / толбо
        cols = np.where(band.sum(axis=0) > 0)[0]
        rows = np.where(band.sum(axis=1) > 0)[0]
        # хэт тусгаарлагдсан толбыг (шугамын үлдэгдэл) тоохгүйн тулд 1-99 перцентиль
        x0, x1 = np.percentile(cols, 1), np.percentile(cols, 99)
        lines.append((int(x0), y0 + rows[0], int(x1) + 1, y0 + rows[-1] + 1))
    return lines, pitch


def save_line(img, mask, box, pad, name):
    h, w = mask.shape
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
    cv2.imwrite(str(OUT / name), img[y0:y1, x0:x1])

    # Цэвэр хувилбар: бэх (бага зэрэг тэлсэн) саарал өнгөөрөө, бусад нь цагаан
    keep = cv2.dilate(mask, np.ones((3, 3), np.uint8))[y0:y1, x0:x1] > 0
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    clean = np.full_like(gray, 255)
    clean[keep] = gray[keep]
    cv2.imwrite(str(OUT_CLEAN / name), clean)
    return x0, y0, x1, y1


def main():
    for d in (OUT, OUT_CLEAN, DEBUG):
        d.mkdir(parents=True, exist_ok=True)
    for page in sorted(PAGES.glob("handwritten*.jpg")):
        img = cv2.imread(str(page))
        mask = ink_mask(img)
        angle = deskew_angle(mask)
        img, mask = rotate(img, angle, (255, 255, 255)), rotate(mask, angle, 0)
        lines, pitch = find_lines(mask, PITCH_OVERRIDE.get(page.stem))
        vis = img.copy()
        for i, box in enumerate(lines, 1):
            x0, y0, x1, y1 = save_line(img, mask, box, max(3, pitch // 8), f"{page.stem}_L{i:02d}.jpg")
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 1)
            cv2.putText(vis, str(i), (max(0, x0 - 14), y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        cv2.imwrite(str(DEBUG / f"{page.stem}_lines.jpg"), vis)
        print(f"{page.name}: {len(lines)} мөр, хазайлт {angle:+.1f}°, мөрийн зай ~{pitch}px")


if __name__ == "__main__":
    main()
