# -*- coding: utf-8 -*-
"""
match_trips.py
--------------
התאמת עצירות (איתוראן) לתעודות משלוח (חשבשבת) מתוך SQLite מקומי.

חדש:
- Fuzzy matching בין עיר/אזור מכתובת העצירה לבין site_name של התעודה (נרמול + אליאסים).
- דגל --candidates-ambiguous-only: מייצא ל-candidates רק עצירות עם יותר ממועמד אחד.
- ממשיך עם: חלון זמן ±days, סינון שעות 05–18, בחירת ההתאמה הקרובה, ואכיפת ייחודיות delivery_id.

שימוש:
python match_trips.py --db logistics.db --out outputs --days 3 --start-hour 5 --end-hour 18 --write-tables
אפשרויות:
  --fuzzy-threshold 0.78
  --no-require-city
  --candidates-ambiguous-only
"""

import argparse
from pathlib import Path
import re
import sqlite3
from difflib import SequenceMatcher
import pandas as pd

# ----------------- Utilities -----------------

_PUNCT_RE = re.compile(r"[^\w\u0590-\u05FF\s-]")  # אותיות/ספרות/עברית/רווח/מקף
_WS_RE = re.compile(r"\s+")
_DASH_RE = re.compile(r"[-‐-–—]+")

# אליאסים נפוצים של ערים/אזורים
CITY_ALIASES = {
    "תא": "תל אביב",
    'ת"א': "תל אביב",
    "תל אביב יפו": "תל אביב",
    "תל-אביב": "תל אביב",
    "רמת-גן": "רמת גן",
    "בני-ברק": "בני ברק",
    "ירושלים-בית": "ירושלים",
}

def normalize_text(s: str | None) -> str:
    """נרמול בסיסי: lower, החלפת מקפים לרווח, הסרת סימני פיסוק, דחיסת רווחים."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s)
    s = _DASH_RE.sub(" ", s)
    s = _PUNCT_RE.sub(" ", s)
    s = s.lower()
    s = _WS_RE.sub(" ", s).strip()
    return s

def normalize_city_alias(city: str) -> str:
    """ממיר אליאסים ידועים (ת\"א->תל אביב וכו')."""
    if not city:
        return ""
    c = city
    # נרמול בסיסי לפני מיפוי
    c_norm = normalize_text(c)
    # החזרת צורה עם רווחים בלי מקפים כבר בוצעה
    for k, v in CITY_ALIASES.items():
        if normalize_text(k) == c_norm:
            return normalize_text(v)
    return c_norm

def extract_city_from_address(address: str | None) -> str:
    """
    מפיק מפתח עיר/אזור מתוך כתובת איתוראן:
    - אם יש פסיקים: החלק האחרון בד"כ העיר ('רח' אלנבי 10, תל אביב' -> 'תל אביב')
    - אחרת: המילה/שתיים האחרונות
    - כולל נרמול אליאסים
    """
    if address is None or (isinstance(address, float) and pd.isna(address)):
        return ""
    raw = str(address)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    candidate = parts[-1] if parts else raw
    cand_norm = normalize_city_alias(candidate)
    if not cand_norm:
        cand_norm = normalize_city_alias(raw)
    toks = cand_norm.split()
    if len(toks) >= 2:
        return " ".join(toks[-2:])
    return toks[0] if toks else ""

def fuzzy_contains_city(city_key: str, site_name: str, threshold: float) -> bool:
    """
    בודק חפיפה חלקית/פאזית בין city_key לבין site_name (שניהם כבר normalized).
    - אם city_key תת-מחרוזת של site_name -> True
    - אחרת, מחשב התאמה פאזית מול כל n-gram באורך 1..3 מילים ב-site_name
      ומחזיר True אם score >= threshold.
    """
    if not city_key:
        return False
    site_norm = normalize_text(site_name)
    if not site_norm:
        return False
    if city_key in site_norm:
        return True

    tokens = site_norm.split()
    for n in (1, 2, 3):
        if len(tokens) < n:
            continue
        for i in range(len(tokens) - n + 1):
            seg = " ".join(tokens[i:i+n])
            score = SequenceMatcher(None, city_key, seg).ratio()
            if score >= threshold:
                return True
    return False

def days_diff_series(doc_dt: pd.Series, start_dt: pd.Series) -> pd.Series:
    """הפרש ימים שלמים (ערך מוחלט) לפי תאריכים מנורמלים (ללא שעות)."""
    return (doc_dt.dt.normalize() - start_dt.dt.normalize()).dt.days.abs()

def days_diff_text(days: pd.Series) -> pd.Series:
    """טקסט אנושי להפרש ימים."""
    def fmt(x):
        if pd.isna(x):
            return ""
        x = int(x)
        if x == 0:
            return "תעודה התקבלה באותו יום"
        if x == 1:
            return "תעודה התקבלה לאחר יום 1"
        return f"תעודה התקבלה בהפרש {x} ימים"
    return days.astype("Int64").apply(fmt)

# ----------------- Data loading -----------------

def load_tables(conn: sqlite3.Connection):
    stops = pd.read_sql_query(
        "SELECT rowid AS stop_id, start_dt, end_dt, driver_name, plate_std, site_address, site_name, duration_min FROM stops",
        conn,
        parse_dates=["start_dt", "end_dt"],
    )
    deliveries = pd.read_sql_query(
        "SELECT rowid AS dn_rowid, delivery_id, doc_dt, customer_name, value_total, vehicle_plate_std, order_id, site_name, driver_name FROM delivery_notes",
        conn,
        parse_dates=["doc_dt"],
    )
    return stops, deliveries

def filter_stops_by_hour(stops: pd.DataFrame, start_hour: int, end_hour: int) -> pd.DataFrame:
    df = stops.copy()
    df = df[df["start_dt"].notna()]
    hours = df["start_dt"].dt.hour
    return df[(hours >= start_hour) & (hours <= end_hour)]

# ----------------- Matching -----------------

def build_candidates(
    stops_f: pd.DataFrame,
    dn: pd.DataFrame,
    days_window: int,
    require_city: bool = True,
    fuzzy_threshold: float = 0.78
) -> pd.DataFrame:
    """
    מייצר מועמדים לפי:
    - plate_std == vehicle_plate_std
    - חלון זמן ±days
    - (ברירת מחדל) התאמה טקסטואלית: עיר/אזור מכתובת העצירה ⊂/≈ site_name בתעודה (fuzzy)
    """
    left = stops_f[stops_f["plate_std"].notna()].copy()
    right = dn[dn["vehicle_plate_std"].notna()].copy()
    if left.empty or right.empty:
        return pd.DataFrame(columns=[])

    cand = left.merge(
        right,
        left_on="plate_std",
        right_on="vehicle_plate_std",
        how="left",
        suffixes=("_stop", "_deliv"),
        copy=False,
    )
    cand = cand[cand["doc_dt"].notna() & cand["start_dt"].notna()].copy()
    if cand.empty:
        return cand

    lower = cand["start_dt"] - pd.Timedelta(days=days_window)
    upper = cand["start_dt"] + pd.Timedelta(days=days_window)
    cand = cand[(cand["doc_dt"] >= lower) & (cand["doc_dt"] <= upper)].copy()
    if cand.empty:
        return cand

    # מפתחות טקסט
    cand["__city_key_stop"] = cand["site_address"].apply(extract_city_from_address)

    # שם אתר של התעודה (עמודה אחרי merge עם suffixes)
    dn_site_col = "site_name_deliv" if "site_name_deliv" in cand.columns else "site_name"
    cand["__site_name_dn"] = cand[dn_site_col].fillna("")

    if require_city:
        # דרוש חיתוך חלקי/פאזי
        mask_city = cand.apply(
            lambda r: fuzzy_contains_city(
                r["__city_key_stop"],
                r["__site_name_dn"],
                threshold=fuzzy_threshold
            ),
            axis=1
        )
        cand = cand[mask_city].copy()
        if cand.empty:
            return cand

    # מרחק זמן לשימוש פנימי
    cand["__abs_seconds_diff"] = (cand["doc_dt"] - cand["start_dt"]).abs().dt.total_seconds()
    cand = cand.sort_values(["stop_id", "__abs_seconds_diff", "doc_dt"])
    return cand

def choose_best_per_stop(candidates: pd.DataFrame) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    return candidates.groupby("stop_id", as_index=False).first()

def enforce_delivery_uniqueness(best: pd.DataFrame) -> pd.DataFrame:
    if best.empty or "delivery_id" not in best.columns:
        return best
    dup_delivery_ids = (
        best["delivery_id"]
        .dropna()
        .astype(str)
        .value_counts()
        .loc[lambda s: s > 1]
        .index
    )
    if len(dup_delivery_ids) == 0:
        return best
    return best[~best["delivery_id"].astype(str).isin(dup_delivery_ids)].copy()

def compute_unmatched(stops_f: pd.DataFrame, deliveries: pd.DataFrame, best_final: pd.DataFrame):
    if best_final.empty:
        return stops_f.copy(), deliveries.copy()
    matched_stop_ids = set(best_final["stop_id"].unique())
    matched_delivery_ids = set(best_final["delivery_id"].dropna().astype(str).unique())
    stops_wo = stops_f[~stops_f["stop_id"].isin(matched_stop_ids)].copy()
    dn_wo = deliveries[~deliveries["delivery_id"].astype(str).isin(matched_delivery_ids)].copy()
    return stops_wo, dn_wo

# ----------------- Export (Hebrew) -----------------

def export_csvs(out_dir: Path, best: pd.DataFrame, candidates: pd.DataFrame, stops_wo: pd.DataFrame, dn_wo: pd.DataFrame, *, candidates_ambiguous_only: bool):
    out_dir.mkdir(parents=True, exist_ok=True)

    def add_days_text(df: pd.DataFrame, include: bool) -> pd.DataFrame:
        if include and (not df.empty) and ("doc_dt" in df.columns) and ("start_dt" in df.columns):
            df = df.copy()
            df["__days_diff"] = days_diff_series(df["doc_dt"], df["start_dt"])
            df["הפרש זמן בין תעודה לעצירה"] = days_diff_text(df["__days_diff"])
        return df

    # Matches
    best_h = add_days_text(best.copy(), include=True).rename(columns={
        "stop_id": "מזהה עצירה",
        "start_dt": "תחילת עצירה",
        "end_dt": "סיום עצירה",
        "driver_name_stop": "נהג",
        "plate_std": "מספר רכב",
        "site_address": "כתובת יעד",
        "site_name_stop": "שם אתר",
        "duration_min": "משך עצירה (דקות)",
        "delivery_id": "מספר תעודת משלוח",
        "doc_dt": "תאריך תעודה",
        "customer_name": "שם לקוח",
        "value_total": "שווי משלוח",
        "driver_name_deliv": "נהג לפי תעודה",
        "__city_key_stop": "עיר/אזור (עצירה)",
    })
    best_cols = [c for c in [
        "מזהה עצירה","תחילת עצירה","סיום עצירה","נהג","מספר רכב","כתובת יעד","שם אתר","משך עצירה (דקות)",
        "מספר תעודת משלוח","תאריך תעודה","שם לקוח","שווי משלוח","נהג לפי תעודה","עיר/אזור (עצירה)","הפרש זמן בין תעודה לעצירה"
    ] if c in best_h.columns]
    best_h = best_h[best_cols]
    best_h.to_csv(out_dir / "התאמות.csv", index=False, encoding="utf-8-sig")

    # Candidates (אפשר אמביוולנטיים בלבד)
    cand = candidates.copy()
    if candidates_ambiguous_only and not cand.empty:
        counts = cand.groupby("stop_id").size()
        ambiguous_ids = set(counts[counts > 1].index)
        cand = cand[cand["stop_id"].isin(ambiguous_ids)].copy()

    cand_h = add_days_text(cand, include=True).rename(columns={
        "stop_id": "מזהה עצירה",
        "start_dt": "תחילת עצירה",
        "end_dt": "סיום עצירה",
        "driver_name_stop": "נהג",
        "plate_std": "מספר רכב",
        "site_address": "כתובת יעד",
        "site_name_stop": "שם אתר",
        "duration_min": "משך עצירה (דקות)",
        "delivery_id": "מספר תעודת משלוח",
        "doc_dt": "תאריך תעודה",
        "customer_name": "שם לקוח",
        "value_total": "שווי משלוח",
        "driver_name_deliv": "נהג לפי תעודה",
        "__city_key_stop": "עיר/אזור (עצירה)",
    })
    cand_cols = best_cols
    cand_h = cand_h[[c for c in cand_cols if c in cand_h.columns]]
    cand_name = "כל_המועמדים_אמביוולנטיים_בלבד.csv" if candidates_ambiguous_only else "כל_המועמדים.csv"
    cand_h.to_csv(out_dir / cand_name, index=False, encoding="utf-8-sig")

    # Stops without delivery
    stops_h = stops_wo.rename(columns={
        "stop_id": "מזהה עצירה",
        "start_dt": "תחילת עצירה",
        "end_dt": "סיום עצירה",
        "driver_name": "נהג",
        "plate_std": "מספר רכב",
        "site_address": "כתובת יעד",
        "site_name": "שם אתר",
        "duration_min": "משך עצירה (דקות)",
    })
    stops_cols = [c for c in [
        "מזהה עצירה","תחילת עצירה","סיום עצירה","נהג","מספר רכב","כתובת יעד","שם אתר","משך עצירה (דקות)"
    ] if c in stops_h.columns]
    stops_h = stops_h[stops_cols]
    stops_h.to_csv(out_dir / "עצירות_ללא_תעודה.csv", index=False, encoding="utf-8-sig")

    # Deliveries without stop
    dn_h = dn_wo.rename(columns={
        "delivery_id": "מספר תעודת משלוח",
        "doc_dt": "תאריך תעודה",
        "customer_name": "שם לקוח",
        "value_total": "שווי משלוח",
        "vehicle_plate_std": "מספר רכב",
        "order_id": "מספר הזמנה",
        "site_name": "שם אתר",
        "driver_name": "נהג לפי תעודה",
    })
    dn_cols = [c for c in [
        "מספר תעודת משלוח","תאריך תעודה","שם לקוח","שווי משלוח","מספר רכב","מספר הזמנה","שם אתר","נהג לפי תעודה"
    ] if c in dn_h.columns]
    dn_h = dn_h[dn_cols]
    dn_h.to_csv(out_dir / "תעודות_ללא_עצירה.csv", index=False, encoding="utf-8-sig")

def write_tables(conn: sqlite3.Connection, best: pd.DataFrame, candidates: pd.DataFrame, stops_wo: pd.DataFrame, dn_wo: pd.DataFrame):
    best.to_sql("matches", conn, if_exists="replace", index=False)
    candidates.to_sql("candidates", conn, if_exists="replace", index=False)
    stops_wo.to_sql("stops_without_delivery", conn, if_exists="replace", index=False)
    dn_wo.to_sql("deliveries_without_stop", conn, if_exists="replace", index=False)

# ----------------- MAIN -----------------

def main():
    ap = argparse.ArgumentParser(description="Match Ituran stops to Hashavshevet delivery notes.")
    ap.add_argument("--db", default="logistics.db", help="SQLite DB path (default: logistics.db)")
    ap.add_argument("--out", default="outputs", help="Output directory for CSVs (default: outputs)")
    ap.add_argument("--days", type=int, default=3, help="Time window ±days (default: 3)")
    ap.add_argument("--start-hour", type=int, default=5, help="Include stops with start_dt hour >= this (default: 5)")
    ap.add_argument("--end-hour", type=int, default=18, help="Include stops with start_dt hour <= this (default: 18)")
    ap.add_argument("--fuzzy-threshold", type=float, default=0.78, help="Fuzzy threshold for city~site match (0..1)")
    ap.add_argument("--no-require-city", action="store_true", help="Do NOT require city/site overlap (debug/looser matching)")
    ap.add_argument("--candidates-ambiguous-only", action="store_true", help="Export only stops with >1 candidates to candidates CSV")
    ap.add_argument("--write-tables", action="store_true", help="Also write results back into SQLite tables")
    args = ap.parse_args()

    db_path = Path(args.db)
    out_dir = Path(args.out)

    if not db_path.exists():
        raise SystemExit(f"DB not found: {db_path}")

    conn = sqlite3.connect(str(db_path))

    stops, deliveries = load_tables(conn)

    # אימות עמודות
    for needed, tbl, name in [
        (["start_dt","plate_std","site_address"], stops, "stops"),
        (["doc_dt","site_name","vehicle_plate_std","delivery_id"], deliveries, "delivery_notes"),
    ]:
        missing = [c for c in needed if c not in tbl.columns]
        if missing:
            conn.close()
            raise SystemExit(f"Missing required columns in '{name}': {missing}. Make sure load_data.py ran successfully.")

    # סינון עצירות לפי שעה
    stops_f = filter_stops_by_hour(stops, args.start_hour, args.end_hour)

    # מועמדים
    candidates = build_candidates(
        stops_f,
        deliveries,
        args.days,
        require_city=not args.no_require_city,
        fuzzy_threshold=args.fuzzy_threshold
    )

    # הטוב לכל עצירה
    best = choose_best_per_stop(candidates)

    # אכיפת ייחודיות delivery_id
    best_unique = enforce_delivery_uniqueness(best)

    # חריגות
    stops_wo, dn_wo = compute_unmatched(stops_f, deliveries, best_unique)

    # יצוא
    export_csvs(out_dir, best_unique, candidates, stops_wo, dn_wo, candidates_ambiguous_only=args.candidates_ambiguous_only)

    # כתיבה ל-DB
    if args.write_tables:
        write_tables(conn, best_unique, candidates, stops_wo, dn_wo)

    # KPI
    print("\n--- KPIs ---")
    print(f"Stops (filtered {args.start_hour:02d}-{args.end_hour:02d}): {len(stops_f)}")
    print(f"Delivery notes:                            {len(deliveries)}")
    print(f"Candidates in ±{args.days} days:           {len(candidates)}")
    print(f"Best-per-stop BEFORE uniqueness:           {len(best)}")
    print(f"Matches AFTER uniqueness enforcement:      {len(best_unique)}")
    print(f"Stops without delivery (final):            {len(stops_wo)}")
    print(f"Deliveries without stop (final):           {len(dn_wo)}")

    conn.close()
    print(f"\nDone. CSVs written to: {out_dir.resolve()}")
    if args.write_tables:
        print(f"Results tables written into {db_path.name}: matches, candidates, stops_without_delivery, deliveries_without_stop")

if __name__ == "__main__":
    main()
