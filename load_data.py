# -*- coding: utf-8 -*-
"""
load_data.py
-------------
טוען קבצי איתוראן + חשבשבת אל SQLite מקומי, עם:
- דילוג שורות כותרת לפי קונפיג.
- פרסינג תאריכים מפורש (ללא אזהרות וללא NaT מיותר).
- עיגול משך עצירה לדקות שלמות (int).
- ניקוי לוחית רישוי למספרים בלבד ויישור שמות עמודות.
- סינון עצירות לא רלוונטיות (שם אתר מכיל "מגרש").
- יצירת אינדקסים לשאילתות מהירות.
טבלאות: stops, delivery_notes
"""

import os
import glob
import sqlite3
from typing import Optional, Any

import numpy as np
import pandas as pd
from datetime import datetime
import re

# ----------------------------- הגדרות כלליות -----------------------------

DB_NAME = "logistics.db"

ITURAN_DIR = "ITURAN_FILES"
HASHAVSHEVET_DIR = "HASHAVSHEVET_FILES"

# מספר שורות דילוג בכותרות הקבצים
ITURAN_HEADER_ROWS = 4          # איתוראן
HASHAVSHEVET_HEADER_ROWS = 2    # חשבשבת

# פורמטי תאריך נפוצים
ITURAN_DT_FORMATS = ["%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"]
HASH_DT_FORMATS   = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"]

# ----------------------------- פונקציות עזר -----------------------------

def clean_col_name(name: Any) -> Any:
    """מסיר BOM/מרכאות/נקודתיים/רווחים מסוף/תחילת שם עמודה."""
    if not isinstance(name, str):
        return name
    s = name.replace("\ufeff", "").strip()
    s = s.replace('"', "").replace(":", "")
    return s

def parse_dt(value: Any, formats: Optional[list[str]] = None, *, dayfirst: bool) -> pd.Timestamp:
    """
    ניסיון פרסינג לפי פורמטים ידועים; אם נכשל — נפילה ל-parser כללי
    (עדיין קובע dayfirst כדי למנוע בלבול dd/mm מול mm/dd).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.to_datetime(value, errors="coerce")
    s = str(value).strip()
    if formats:
        for fmt in formats:
            try:
                return pd.to_datetime(s, format=fmt)
            except Exception:
                pass
    # fallback כללי אך מפורש עם dayfirst כדי להימנע מאזהרה וחוסר עקביות
    return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)

def clean_plate(value: Any) -> Optional[str]:
    """שומר רק ספרות מלוחית/מספר רכב."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    return digits or None

def parse_driver_tag(value: Any) -> Optional[str]:
    """
    באיתוראן לעיתים 'שם נהג <מזהה מספרי>'.
    נחזיר את שם הנהג (כל הטקסט פרט לטוקן הספרתי האחרון, אם קיים).
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    parts = str(value).strip().split()
    if len(parts) >= 2 and parts[-1].isdigit():
        return " ".join(parts[:-1])
    return str(value).strip() or None

def hms_to_minutes_int(value: Any) -> Optional[int]:
    """ממיר 'HH:MM:SS' או 'MM:SS' לדקות שלמות (int, עם עיגול)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        parts = str(value).strip().split(":")
        if len(parts) == 3:
            h, m, s = map(int, parts)
            total = h * 60 + m + s / 60.0
        elif len(parts) == 2:
            m, s = map(int, parts)
            total = m + s / 60.0
        else:
            return None
        return int(round(total))
    except Exception:
        return None

def ensure_indexes(conn: sqlite3.Connection) -> None:
    """אינדקסים לשיפור ביצועים בשלב החיתוך/דוחות."""
    ix_sql = [
        "CREATE INDEX IF NOT EXISTS idx_stops_plate      ON stops(plate_std);",
        "CREATE INDEX IF NOT EXISTS idx_stops_startdt    ON stops(start_dt);",
        "CREATE INDEX IF NOT EXISTS idx_delivery_plate   ON delivery_notes(vehicle_plate_std);",
        "CREATE INDEX IF NOT EXISTS idx_delivery_docdt   ON delivery_notes(doc_dt);",
        "CREATE INDEX IF NOT EXISTS idx_delivery_id      ON delivery_notes(delivery_id);",
    ]
    cur = conn.cursor()
    for q in ix_sql:
        cur.execute(q)
    conn.commit()

def normalize_site_text(value: Any) -> Optional[str]:
    """
    מנקה טקסטי אתר/כתובת:
    - מסיר '...' בתחילת הטקסט (כולל האליפסיס היוניקודי …)
    - מסיר מקפים/רווחים מיותרים בתחילה
    - מאחד רווחים כפולים
    - מחזיר None אם נשאר ריק
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    t = str(value).strip()
    # הסרת נקודות מובילות: "..." או "……" או "…"
    t = re.sub(r'^[\.\u2026\s]+', '', t)
    # הסרת מקפים/קווים מובילים אם נשארו
    t = re.sub(r'^[\-\–\—\s]+', '', t)
    # איחוד רווחים
    t = re.sub(r'\s+', ' ', t)
    t = t.strip()
    return t if t else None

# ----------------------------- קריאת איתוראן -----------------------------

def read_ituran_excel(path: str) -> pd.DataFrame:
    """
    קורא קובץ איתוראן:
    - דילוג 4 שורות כותרת (ברירת מחדל), עם fallback אם המבנה שונה.
    - ניסיון מיפוי שמות/עמדות לשדות סטנדרטיים.
    - פרסינג תאריכים ויצירת plate_std, driver_name, duration_min (int).
    - סינון 'מגרש' מתוך שם אתר (לא רלוונטי).
    """
    try:
        df = pd.read_excel(path, header=ITURAN_HEADER_ROWS)
    except Exception as e:
        print(f"  · אזהרה: קריאה עם header={ITURAN_HEADER_ROWS} נכשלה ({e}). מנסה fallback ללא header.")
        df = pd.read_excel(path)

    df.columns = [clean_col_name(c) for c in df.columns]
    cols = df.columns.tolist()

    # מיפוי שמות שכיחים -> סטנדרט
    name_map_candidates = {
        "זמן ההודעה": "start_dt",
        "זמן תחילת העצירה": "start_dt",
        "זמן סיום העצירה": "end_dt",
        "משך עצירה": "stop_duration",
        "כתובת האתר": "site_address",
        "שם האתר": "site_name",
        "תג זיהוי": "driver_tag",
        "מרחק בק\"מ": "distance_km",
        "מרחק בק\"מ ": "distance_km",
        "מרחק בק\"מ.": "distance_km",
        "מרחק בק\"מ‎": "distance_km",
        "מס' רישוי": "plate_raw",
        "מס רישוי": "plate_raw",
        "מספר רישוי": "plate_raw",
    }

    # החלה רכה של המיפוי לפי שמות העמודות בפועל
    rename_soft = {c: name_map_candidates.get(c, c) for c in cols}
    df = df.rename(columns=rename_soft)

    # fallback לפי עמדות נפוצות, אם חסרים שדות קריטיים
    need = {"start_dt", "end_dt", "stop_duration", "site_address", "site_name", "driver_tag", "distance_km", "plate_raw"}
    if len(set(df.columns) & need) < 3 and len(cols) >= 9:
        # 0 start_dt, 1 driver_tag, 2 distance, 3 plate_raw, 5 site_address, 6 site_name, 7 stop_duration, 8 end_dt
        try:
            pos_map = {
                df.columns[0]: "start_dt",
                df.columns[1]: "driver_tag",
                df.columns[2]: "distance_km",
                df.columns[3]: "plate_raw",
                df.columns[5]: "site_address",
                df.columns[6]: "site_name",
                df.columns[7]: "stop_duration",
                df.columns[8]: "end_dt",
            }
            df = df.rename(columns=pos_map)
        except Exception:
            pass

    keep = [c for c in ["start_dt", "end_dt", "driver_tag", "distance_km", "plate_raw", "site_address", "site_name", "stop_duration"] if c in df.columns]
    df = df[keep].copy()

    # פרסינג תאריכים של איתוראן (DD/MM/YYYY HH:mm[:ss])
    if "start_dt" in df:
        df["start_dt"] = df["start_dt"].apply(lambda v: parse_dt(v, ITURAN_DT_FORMATS, dayfirst=True))
    if "end_dt" in df:
        df["end_dt"] = df["end_dt"].apply(lambda v: parse_dt(v, ITURAN_DT_FORMATS, dayfirst=True))

    # נרמול שם אתר וכתובת (הסרת "..." וכד')
    if "site_name" in df:
        df["site_name"] = df["site_name"].apply(normalize_site_text)
    if "site_address" in df:
        df["site_address"] = df["site_address"].apply(normalize_site_text)

    # ✅ סינון "מגרש" (אחרי נרמול site_name)
    if "site_name" in df:
        before_yard = len(df)
        yard_mask = df["site_name"].fillna("").str.contains("מגרש", case=False, regex=False)
        df = df[~yard_mask].copy()
        removed_yard = before_yard - len(df)
        if removed_yard > 0:
            print(f"  · סינון איתוראן: הוסרו {removed_yard} שורות עם שם אתר המכיל 'מגרש'.")

    # נהג, לוחית, משך (דקות שלמות)
    if "driver_tag" in df:
        df["driver_name"] = df["driver_tag"].apply(parse_driver_tag)
    else:
        df["driver_name"] = None

    if "plate_raw" in df:
        df["plate_std"] = df["plate_raw"].apply(clean_plate)
    else:
        df["plate_std"] = None

    if "stop_duration" in df:
        df["duration_min"] = df["stop_duration"].apply(hms_to_minutes_int)
    else:
        df["duration_min"] = None

    # נשמור רק רשומות תקינות מינימלית
    if "start_dt" in df and "plate_std" in df:
        before = len(df)
        df = df[df["start_dt"].notna() & df["plate_std"].notna()]
        after = len(df)
        dropped = before - after
        if dropped > 0:
            print(f"  · סינון איתוראן: הוסרו {dropped} שורות ללא start_dt/plate_std.")

    # עמודות סופיות ל-stops
    for col in ["site_address", "site_name", "distance_km", "duration_min"]:
        if col not in df.columns:
            df[col] = None

    return df[["start_dt", "end_dt", "driver_name", "plate_std", "site_address", "site_name", "duration_min"]]

# ----------------------------- קריאת חשבשבת -----------------------------

def read_hashavshevet_excel(path: str) -> pd.DataFrame:
    """
    קורא קובץ חשבשבת:
    - דילוג 2 שורות כותרת, עם fallback.
    - מיפוי שמות שכיחים לשדות סטנדרטיים.
    - פרסינג doc_dt + ניקוי vehicle_plate -> vehicle_plate_std.
    - הסרת כפילויות לפי delivery_id (אם קיים).
    """
    try:
        df = pd.read_excel(path, header=HASHAVSHEVET_HEADER_ROWS)
    except Exception as e:
        print(f"  · אזהרה: קריאה עם header={HASHAVSHEVET_HEADER_ROWS} נכשלה ({e}). מנסה fallback ללא header.")
        df = pd.read_excel(path)

    df.columns = [clean_col_name(c) for c in df.columns]

    rename_map = {
        "שם לקוח": "customer_name",
        "מספר מסמך": "delivery_id",
        "תאריך אסמכתא": "doc_dt",
        'סה"כ בתנועה': "value_total",
        "סהכ בתנועה": "value_total",
        "מס' רכב": "vehicle_plate",
        "מס' רכב ": "vehicle_plate",
        "מס' רכב.": "vehicle_plate",
        "מס' הזמנה": "order_id",
        "שם האתר": "site_name",
        "שם הנהג": "driver_name",
    }

    df = df.rename(columns={c: rename_map.get(c, c) for c in df.columns})

    # תת סט רלוונטי
    keep = ["delivery_id", "doc_dt", "customer_name", "value_total", "vehicle_plate", "order_id", "site_name", "driver_name"]
    have = [c for c in keep if c in df.columns]
    df = df[have].copy()

    # תאריך חשבשבת (בדרך כלל ISO)
    if "doc_dt" in df:
        df["doc_dt"] = df["doc_dt"].apply(lambda v: parse_dt(v, HASH_DT_FORMATS, dayfirst=False))

    # מפתח ראשי כתו-מחרוזת
    if "delivery_id" in df:
        df["delivery_id"] = df["delivery_id"].astype(str)

    # לוחית סטנדרטית
    if "vehicle_plate" in df:
        df["vehicle_plate_std"] = df["vehicle_plate"].apply(clean_plate)
    else:
        df["vehicle_plate_std"] = None

    # נרמול שם אתר
    if "site_name" in df:
        df["site_name"] = df["site_name"].apply(normalize_site_text)

    # הסרת כפילויות לפי delivery_id (אם קיים)
    if "delivery_id" in df:
        before = len(df)
        df = df.drop_duplicates(subset=["delivery_id"], keep="first")
        removed = before - len(df)
        if removed > 0:
            print(f"  · הוסרו {removed} כפילויות (delivery_id).")

    # עמודות סופיות ל-delivery_notes
    for col in ["customer_name", "value_total", "vehicle_plate_std", "order_id", "site_name", "driver_name"]:
        if col not in df.columns:
            df[col] = None

    return df[["delivery_id", "doc_dt", "customer_name", "value_total",
               "vehicle_plate_std", "order_id", "site_name", "driver_name"]]

# ----------------------------- MAIN -----------------------------

def main() -> None:
    print(f"מתחבר למסד הנתונים: {DB_NAME}...")
    conn = sqlite3.connect(DB_NAME)
    print("התחברות הצליחה.\n")

    # --- איתוראן ---
    print(f"מעבד קבצים מתיקיית '{ITURAN_DIR}'...")
    ituran_files = glob.glob(os.path.join(ITURAN_DIR, "*.xlsx"))
    all_stops = []
    if not ituran_files:
        print(f"!!! אזהרה: לא נמצאו קבצים בתיקייה '{ITURAN_DIR}'.")
    for file_path in ituran_files:
        try:
            df_stop = read_ituran_excel(file_path)
            all_stops.append(df_stop)
            print(f"  - נקראו {len(df_stop)} רשומות מתוך {os.path.basename(file_path)}")
        except Exception as e:
            print(f"  - !!! שגיאה בעיבוד {file_path}: {e}")

    if all_stops:
        df_stops = pd.concat(all_stops, ignore_index=True)
        # כתיבה (דריסה) לטבלה 'stops'
        df_stops.to_sql("stops", conn, if_exists="replace", index=False)
        print(f"טעינת איתוראן הושלמה: {len(df_stops)} רשומות לטבלת 'stops'.")
    else:
        print("!!! אזהרה: לא נטענו רשומות איתוראן.")

    # --- חשבשבת ---
    print(f"\nמעבד קבצים מתיקיית '{HASHAVSHEVET_DIR}'...")
    hash_files = glob.glob(os.path.join(HASHAVSHEVET_DIR, "*.xlsx"))
    all_notes = []
    if not hash_files:
        print(f"!!! אזהרה: לא נמצאו קבצים בתיקייה '{HASHAVSHEVET_DIR}'.")
    for file_path in hash_files:
        try:
            df_note = read_hashavshevet_excel(file_path)
            all_notes.append(df_note)
            print(f"  - נקראו {len(df_note)} רשומות מתוך {os.path.basename(file_path)}")
        except Exception as e:
            print(f"  - !!! שגיאה בעיבוד {file_path}: {e}")

    if all_notes:
        df_delivery = pd.concat(all_notes, ignore_index=True)
        df_delivery.to_sql("delivery_notes", conn, if_exists="replace", index=False)
        print(f"טעינת חשבשבת הושלמה: {len(df_delivery)} רשומות לטבלת 'delivery_notes'.")
    else:
        print("!!! אזהרה: לא נטענו רשומות חשבשבת.")

    # אינדקסים
    ensure_indexes(conn)

    conn.close()
    print(f"\nתהליך הטעינה הושלם. מסד הנתונים '{DB_NAME}' מעודכן ומוכן.")

if __name__ == "__main__":
    main()
