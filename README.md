# Монгол гар бичмэл таних (TrOCR fine-tuning)

> Handwritten Mongolian Cyrillic OCR. Splits a page photo into lines with OpenCV, then reads each line with a fine-tuned TrOCR model. Character F1 on two held-out pages: 58.1% before fine-tuning, 94.1% after.

Дэвтрийн хуудасны зургийг мөрөөр хувааж, мөр бүрийг текст болгодог. Хичээлийн төсөл (ШУТИС, F.CSM303).

## Үр дүн

Тест нь сургалтад ороогүй 2 хуудас, 25 мөр.

| Загвар | CER ↓ | WER ↓ | Тэмдэгтийн F1 ↑ |
|---|---|---|---|
| Tesseract (otsu + morph, rus) | 0.802 | 1.000 | 26.7% |
| TrOCR, сургахаас өмнө | 0.492 | 0.878 | 58.1% |
| TrOCR, сургасны дараа | 0.080 | 0.301 | 94.0% |
| **TrOCR, сургасны дараа + ансамбль** | 0.082 | 0.293 | **94.1%** |

Эцсийн хувилбарыг тест биш, validation дээрх CER-ээр сонгосон.

![Сургалтын явц](results/fig_training.png)

## Хэрхэн ажилладаг вэ

1. `segment_lines.py`: бэхийг цаасны шугамаас ялгаж, хазайлтыг засаад, хэвтээ проекцоор мөрүүдийг олно.
2. `tight_crop.py`: мөрийн хоёр талын хоосон хэсгийг тайрна. TrOCR зургийг 384×384 болгодог тул үүнгүйгээр үсэг хэт жижигрэнэ.
3. `train_trocr.ipynb`: [kazars24/trocr-base-handwritten-ru](https://huggingface.co/kazars24/trocr-base-handwritten-ru) загварыг 259 мөр дээр augmentation-тай сургана (Colab T4, 41 минут).
4. `recognize.py`: сургасан загвараар шинэ хуудас уншина.

Ансамбль нь эх болон цэвэрлэсэн зургийн танилтаас загварын итгэл өндөртэйг нь мөр бүрээр сонгодог.

## Ажиллуулах

```bash
pip install -r requirements.txt
python recognize.py huudas.jpg
```

Сургасан жин (~640 MB) репод байхгүй. Өөрөө сургаад `trocr-finetuned/best/`-д тавина. Сургаагүй суурь загвараар туршиж болно, гэхдээ үр дүн нь муу:

```bash
python recognize.py huudas.jpg --model kazars24/trocr-base-handwritten-ru
```

## Өгөгдөл

19 хуудас гар бичмэл ашигласан. Зарим хуудсанд сурагчийн нэр, сургууль бичигдсэн тул зураг, шошгыг нийтлээгүй. Өөрийн өгөгдлөөр сургах бол:

```
dataset/pages/handwritten01.jpg ...
dataset/labels.tsv        # handwritten01_L01<TAB>мөрийн текст
```

`python segment_lines.py`, дараа нь `python tight_crop.py` ажиллуулна. Хуваалтыг `ocr_utils.py` болон notebook доторх `SPLIT_BY_PAGE`-д заана. Нэг хүний бичмэл train, test хоёрт зэрэг орохоос сэргийлж хуудсаар хуваадаг.

## Хязгаарлалт

- Бүх хуудас нэг шүлэг (Д.Нацагдорж, «Миний нутаг»). Загвар шүлгийн үгсийг цээжилсэн байх магадлалтай, өөр текст дээр 94%-д хүрнэ гэж үзэж болохгүй.
- Шүлгийн бус мөр дээр алдаа их: сургууль, нэр бичсэн нэг мөрийн CER 0.45.
- Тест жижиг, ердөө 25 мөр.
- Гол төлөв цэнхэр бэхтэй бичмэл дээр туршсан.

Код бичихэд AI туслах (Claude) ашигласан.
