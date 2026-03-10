import csv
import zipfile
import base64

from io import BytesIO
from flask import Flask, render_template, request, send_file
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment   

from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Image as RLImage, Spacer
from reportlab.lib import colors

from reportlab.platypus import Paragraph
from reportlab.lib.styles import getSampleStyleSheet


def create_excel(groups):
    wb = Workbook()
    ws = wb.active
    ws.title = "Reports"

    headers = ["ID Bệnh Nhân", "Report ID", "Phát hiện", "Chuẩn đoán", "Ngày", "Ảnh"]
    ws.append(headers)

    column_widths = {"A": 22, "B": 10, "C": 22, "D": 70, "E": 20, "F": 18}
    for col, w in column_widths.items():
        ws.column_dimensions[col].width = w

    for cell in ws[1]:
        cell.alignment = Alignment(horizontal="center", vertical="center")

    row_idx = 2

    for group in groups:
        patient_id = group["patient_id"]
        reports = group["reports"]
        start_row = row_idx

        for rep in reports:
            img_base64 = rep["image"]

            ws.append([
                patient_id,
                rep["report_id"],
                rep["prediction"],
                rep["caption"],
                rep["created_at"],
                ""
            ])

            ws.row_dimensions[row_idx].height = 90

            if img_base64:
                img_bytes = base64.b64decode(img_base64)
                img_stream = BytesIO(img_bytes)
                xl_img = XLImage(img_stream)
                xl_img.width = 110
                xl_img.height = 110
                ws.add_image(xl_img, f"F{row_idx}")

            row_idx += 1

        if row_idx - start_row > 1:
            ws.merge_cells(start_row=start_row, start_column=1,
                           end_row=row_idx-1, end_column=1)
            ws.cell(start_row, 1).alignment = Alignment(horizontal="center", vertical="center")

    # Căn giữa toàn file
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf



def create_pdf(groups):
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    for group in groups:
        patient_id = group["patient_id"]

        elements.append(Paragraph(f"<b>Bệnh nhân:</b> {patient_id}", styles["Heading2"]))
        elements.append(Spacer(1, 12))

        data = [["Report ID", "Phát hiện", "Chuẩn đoán", "Ngày"]]
        for rep in group["reports"]:
            data.append([
                rep["report_id"],
                rep["prediction"],
                rep["caption"],
                rep["created_at"]
            ])

        table = Table(data, colWidths=[55, 90, 220, 60])
        table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('GRID', (0, 0), (-1, -1), 0.8, colors.black),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ]))

        elements.append(table)
        elements.append(Spacer(1, 25))

    doc.build(elements)
    buf.seek(0)
    return buf

