import os
from keras.preprocessing.image import load_img, img_to_array
import numpy as np
from caption_model import run_caption_on_image
from tensorflow.keras.models import load_model

# --- Cấu hình ---
FOLDER_A = r"C:\Users\ADMIN\Downloads\Bio\Bao_Cao_Y_Te\Images"  # dùng r"" để tránh lỗi \U
OUTPUT_TXT = "normal_images.txt"

resnet_model = load_model("best_resnet50_model.h5")
CLASS_NAMES = ['COVID19', 'NORMAL', 'PNEUMONIA']

# --- Lưu tên ảnh thỏa điều kiện ---
normal_images_with_normal_word = []

# --- Duyệt tất cả ảnh trong folder ---
for filename in os.listdir(FOLDER_A):
    if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    image_path = os.path.join(FOLDER_A, filename)
    try:
        # Phân loại ảnh
        image = load_img(image_path, target_size=(256, 256))
        image_array = img_to_array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        pred = resnet_model.predict(image_array)
        class_idx = np.argmax(pred, axis=1)[0]
        predicted_class = CLASS_NAMES[class_idx]

        # Chỉ tạo caption cho ảnh NORMAL
        if predicted_class == "NORMAL":
            caption = run_caption_on_image(image_path, image_path)
            if "normal" in caption.lower():
                normal_images_with_normal_word.append(filename)

    except Exception as e:
        print(f"Lỗi xử lý {filename}: {e}")

# --- Xuất ra file txt ---
with open(OUTPUT_TXT, "w") as f:
    for fname in normal_images_with_normal_word:
        f.write(fname + "\n")

print(f"Số ảnh thỏa điều kiện: {len(normal_images_with_normal_word)}")
print(f"Đã lưu tên ảnh vào {OUTPUT_TXT}")
