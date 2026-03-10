import sqlite3
from datetime import datetime
DB_NAME = "diagnosis.db"

# ================= INIT DB
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    # BẢNG PATIENT
    c.execute("""
        CREATE TABLE IF NOT EXISTS patient (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT UNIQUE,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # BẢNG REPORT (LƯU ẢNH BASE64 TEXT)
    c.execute("""
        CREATE TABLE IF NOT EXISTS report (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            prediction TEXT,
            caption TEXT,
            image TEXT,
            created_at TEXT,
            FOREIGN KEY (patient_id) REFERENCES patient(id)
        )
    """)

    conn.commit()
    conn.close()

# ================= GET/CREATE PATIENT
def get_or_create_patient(patient_name):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT id FROM patient WHERE patient_id = ?", (patient_name,))
    row = c.fetchone()
    if row:
        patient_db_id = row[0]
    else:
        c.execute("INSERT INTO patient (patient_id) VALUES (?)", (patient_name,))
        conn.commit()
        patient_db_id = c.lastrowid
    conn.close()
    return patient_db_id

# ================= INSERT REPORT
def insert_report(patient_db_id, prediction, caption, image_base64):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    created_at = datetime.now().strftime("%d-%m-%Y")
    c.execute("""
        INSERT INTO report (patient_id, prediction, caption, image, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (patient_db_id, prediction, caption, image_base64, created_at))
    conn.commit()
    conn.close()

# ================= GET ALL REPORTS
def get_all_reports():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT patient_id, prediction, caption, image, created_at FROM report ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    
    return [
        {
            "patient_id": row[0],
            "prediction": row[1],
            "caption": row[2],
            "image_base64": row[3],
            "created_at": row[4]
        }
        for row in rows
    ]


def get_all_reports_grouped():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()

    c.execute("""
        SELECT 
            patient.patient_id,
            report.id,
            report.prediction,
            report.caption,
            report.image,
            report.created_at
        FROM report
        JOIN patient ON report.patient_id = patient.id
        ORDER BY patient.patient_id, report.id
    """)

    rows = c.fetchall()
    conn.close()

    grouped = {}
    for row in rows:
        patient_id, report_id, prediction, caption, image, created_at = row

        if patient_id not in grouped:
            grouped[patient_id] = {
                "patient_id": patient_id,
                "reports": []
            }

        # ❗ Thêm image vào từng report
        grouped[patient_id]["reports"].append({
            "report_id": report_id,
            "prediction": prediction,
            "caption": caption,
            "created_at": created_at,
            "image": image         # << FIX QUAN TRỌNG
        })

    return list(grouped.values())
