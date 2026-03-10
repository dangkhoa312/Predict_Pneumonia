import base64
import os
from io import BytesIO
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array

from .db_utils import *



def detect_disease(image_path, model, class_names):
    try:
        #Tiền xử lý cho model phát hiện bệnh
        image = load_img(image_path, target_size=(256, 256))
        image_array = img_to_array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        #Phát hiện bệnh
        pred = model.predict(image_array)
        class_idx = np.argmax(pred, axis=1)[0]
        confidence = np.max(pred) * 100

        return f"{class_names[class_idx]} ({confidence:.2f}%)"

    except Exception as e:
        return f"Lỗi phân loại: {e}"
    

def generate_caption(image_path, caption_function):
    try:
        caption = caption_function(image_path, image_path)
        return caption
    except Exception as e:
        return f"Lỗi sinh caption: {e}"
    

def save_to_database(filename, prediction, caption, image_bytes_base64):
    try:
        patient_db_id = get_or_create_patient(filename)

        insert_report(
            patient_db_id=patient_db_id,
            prediction=prediction,
            caption=caption,
            image_base64=image_bytes_base64
        )
    except Exception as e:
        print("Lỗi lưu database:", e)