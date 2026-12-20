"""Lab6-д дахин дахин хэрэглэгдэх функцууд: өгөгдөл хуваах, нормчлол, үнэлгээ."""
import re
import unicodedata
from pathlib import Path

import jiwer
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "dataset"

# Хуваалтыг ХУУДСААР (= бичээчээр) хийнэ: нэг хүний бичмэл хоёр хуваалтад зэрэг орохгүй.
# 10, 11 нь нэг дэвтрийн хоёр хуудас (нэг бичээч) тул хамт train-д.
SPLIT_BY_PAGE = {
    "train": ["handwritten04", "handwritten05", "handwritten06", "handwritten07",
              "handwritten09", "handwritten10", "handwritten11",
              "handwritten12", "handwritten13", "handwritten14", "handwritten15",
              "handwritten16", "handwritten17", "handwritten18", "handwritten19"],
    "val": ["handwritten03", "handwritten08"],
    "test": ["handwritten01", "handwritten02"],
}


LATIN_TO_CYR = str.maketrans("aceopxykm", "асеорхукм")


def load_labels():
    rows = []
    for line in (DATA / "labels.tsv").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, text = line.split("\t", 1)
        if text.strip() == "DROP":
            continue
        rows.append({"image": f"images/{name}.jpg", "text": text.strip(),
                     "page": name.split("_")[0]})
    return pd.DataFrame(rows)


def make_splits():
    df = load_labels()
    page2split = {p: s for s, pages in SPLIT_BY_PAGE.items() for p in pages}
    df["split"] = df["page"].map(page2split)
    for s in SPLIT_BY_PAGE:
        df[df.split == s][["image", "text"]].to_csv(DATA / f"{s}.csv", index=False, encoding="utf-8")
    return df


def normalize(text):
    """Үнэлгээний нормчлол (бүх загварт ижил):
    жижиг үсэг, цэг таслалыг хасах, латин үсгийг ижил хэлбэртэй кирилл болгох,
    илүү зайг шахах. Латин a/o/p/x... нь кирилл а/о/р/х-тэй яг адилхан харагддаг
    тул загвар заримдаа латинаар гаргадаг - үүнийг алдаа гэж тооцохгүй."""
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = text.translate(LATIN_TO_CYR)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def char_f1(truths, preds):
    """Тэмдэгтийн түвшний F1.
    Levenshtein alignment-аар (jiwer.process_characters) тэмдэгт бүрийг тааруулна:
      TP = таарсан (hits), FP = илүү/буруу таамагласан (ins + sub),
      FN = алгассан/буруу (del + sub).
    Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1 = 2PR/(P+R)."""
    out = jiwer.process_characters(truths, preds)
    tp, s, d, i = out.hits, out.substitutions, out.deletions, out.insertions
    p = tp / (tp + s + i) if tp + s + i else 0.0
    r = tp / (tp + s + d) if tp + s + d else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0, p, r


def evaluate(truths, preds):
    t = [normalize(x) for x in truths]
    p = [normalize(x) if normalize(x) else "∅" for x in preds]  # хоосон гаралтыг алдаа гэж тоолно
    f1, prec, rec = char_f1(t, p)
    return {"CER": jiwer.cer(t, p), "WER": jiwer.wer(t, p),
            "charP": prec, "charR": rec, "charF1": f1}


if __name__ == "__main__":
    df = make_splits()
    print(df.groupby("split").size().to_string())
    print("нийт:", len(df))
