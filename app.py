from flask import Flask, render_template, request
from keras.preprocessing.image import load_img
from keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import numpy as np
import pickle, os, cv2


from caption_model import *

from openpyxl import Workbook
from flask import send_file
from io import BytesIO

from utils.export_utils import *
from utils.predict_utils import *
from utils.db_utils import *


app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True
init_db()

resnet_model = load_model("./model_restnet/best_resnet50_model.h5")
CLASS_NAMES = ['COVID19', 'NORMAL', 'PNEUMONIA']

UPLOAD_DIR = "static/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def clean_static(folder_path):
    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
        return

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        try:
            if os.path.isfile(file_path):
                os.remove(file_path)
        except Exception as e:
            print(f"Không thể xóa {file_path}: {e}")



@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        imagefile = request.files.get("imagefile", None)
        if not imagefile:
            return render_template("index.html", prediction="Không có ảnh upload")

        clean_static(UPLOAD_DIR)

        # Lưu Base64
        image_bytes = imagefile.read()
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

        # Lưu file vật lý
        image_path = os.path.join(UPLOAD_DIR, imagefile.filename)
        with open(image_path, "wb") as f:
            f.write(image_bytes)

        # Reset stream
        imagefile.stream.seek(0)

        # Detect bệnh
        classification_result = detect_disease(
            image_path=image_path,
            model=resnet_model,
            class_names=CLASS_NAMES
        )

        # Sinh chuẩn đoán
        caption = generate_caption(
            image_path=image_path,
            caption_function=run_caption_on_image
        )

        # Lưu DB
        save_to_database(
            filename=imagefile.filename,
            prediction=classification_result,
            caption=caption,
            image_bytes_base64=image_base64
        )

        return render_template(
            "index.html",
            prediction=classification_result,
            caption=caption,
            image_path=image_path,
        )
    else:
        # Nếu truy cập GET, chỉ render trang trống
        return render_template("index.html")






@app.route("/export-all")
def export_all():
    groups = get_all_reports_grouped()

    excel_buffer = create_excel(groups)


    excel_buffer.seek(0)


    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.writestr("medical_report.xlsx", excel_buffer.read())


    zip_buffer.seek(0)

    return send_file(
        zip_buffer,
        as_attachment=True,
        download_name="medical_reports.zip",
        mimetype="application/zip"
    )


@app.route("/view-reports")
def view_reports():
    reports = get_all_reports_grouped()  
    return render_template("view_reports.html", reports=reports, active_page="reports")

if __name__ == '__main__':
    app.run(port=3000, debug=True)

