import os

# PaddleOCR fixes
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"

from ultralytics import YOLO
from paddleocr import PaddleOCR
import cv2

# ==========================================
# CONFIG
# ==========================================

MODEL_PATH = r"C:\Users\Admin\OneDrive\Desktop\Exraction\runs\detect\train-7\weights\best.pt"
IMAGE_PATH = r"C:\Users\Admin\Downloads\image1.jpeg"
OUTPUT_DIR = r"C:\Users\Admin\OneDrive\Desktop\Exraction\outputs\ocr_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# LOAD MODELS
# ==========================================

model = YOLO(MODEL_PATH)

ocr = PaddleOCR(
    use_angle_cls=False,
    lang="en",
    show_log=False
)

# ==========================================
# READ IMAGE
# ==========================================

img = cv2.imread(IMAGE_PATH)

if img is None:
    raise Exception(f"Cannot read image: {IMAGE_PATH}")

img_height, img_width = img.shape[:2]
img_center_x = img_width // 2

# ==========================================
# YOLO DETECTION
# ==========================================

results = model.predict(
    source=IMAGE_PATH,
    conf=0.25,
    verbose=False
)

all_text = []

for r in results:

    boxes = r.boxes

    for i, box in enumerate(boxes):

        conf = float(box.conf[0])

        if conf < 0.25:
            continue

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].cpu().numpy()
        )

        crop = img[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        # ==========================================
        # MIRROR DETECTION
        # ==========================================

        box_center_x = (x1 + x2) // 2

        is_mirror = abs(
            box_center_x - img_center_x
        ) > img_width * 0.15

        if is_mirror:
            crop_for_ocr = cv2.flip(crop, 1)
            label_type = "Mirror"
        else:
            crop_for_ocr = crop
            label_type = "Center"

        # ==========================================
        # SAVE CROP
        # ==========================================

        crop_path = os.path.join(
            OUTPUT_DIR,
            f"label_{i+1}.jpg"
        )

        cv2.imwrite(
            crop_path,
            crop_for_ocr
        )

        # ==========================================
        # OCR
        # ==========================================

        extracted_text = []

        try:

            result = ocr.ocr(
                crop_for_ocr,
                cls=False
            )

            if result and result[0]:

                for line in result[0]:

                    text = line[1][0]
                    score = line[1][1]

                    # Keep only meaningful text
                    if (
                        score > 0.50 and
                        len(text.strip()) > 1
                    ):
                        extracted_text.append(text)

        except Exception as e:

            print(
                f"OCR Error Label {i+1}: {e}"
            )

        # ==========================================
        # PRINT ONLY LABELS WITH TEXT
        # ==========================================

        if len(extracted_text) > 0:

            print("\n" + "=" * 50)
            print(
                f"Label {i+1} ({label_type})"
            )
            print("=" * 50)

            for txt in extracted_text:
                print(txt)

            all_text.extend(extracted_text)

        # ==========================================
        # SAVE TEXT FILE
        # ==========================================

        txt_path = os.path.join(
            OUTPUT_DIR,
            f"label_{i+1}.txt"
        )

        with open(
            txt_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "\n".join(extracted_text)
            )

        # ==========================================
        # DRAW BOX
        # ==========================================

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            img,
            f"Label {i+1}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

# ==========================================
# SAVE ANNOTATED IMAGE
# ==========================================

annotated_path = os.path.join(
    OUTPUT_DIR,
    "detected_labels.jpg"
)

cv2.imwrite(
    annotated_path,
    img
)

# ==========================================
# SAVE COMBINED TEXT
# ==========================================

combined_text_file = os.path.join(
    OUTPUT_DIR,
    "all_extracted_text.txt"
)

with open(
    combined_text_file,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "\n".join(all_text)
    )

print("\n===================================")
print("OCR COMPLETED")
print(f"Results saved to:\n{OUTPUT_DIR}")
print("===================================")