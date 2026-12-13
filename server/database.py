"""
SmartWork AI - Central Database Layer
Implements MySQL (for production VPS) with seamless SQLite local fallback.
Tables strictly mirror Image 1 specifications:
  - employees
  - devices
  - work_sessions
  - activity_logs
  - xbee_logs
"""

import os
import json
import sqlite3
import hashlib
import datetime
import threading
from collections import deque
from typing import List, Dict, Optional, Any

DB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smartwork.db")

# Optional MySQL support via pymysql or mysql.connector if configured
MYSQL_HOST = os.getenv("MYSQL_HOST")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", 3306))
MYSQL_USER = os.getenv("MYSQL_USER")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD")
MYSQL_DB = os.getenv("MYSQL_DB", "smartwork_ai")

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def get_connection():
    """Returns a database connection (SQLite by default, or MySQL if configured)."""
    if MYSQL_HOST and MYSQL_USER:
        try:
            import pymysql
            return pymysql.connect(
                host=MYSQL_HOST,
                port=MYSQL_PORT,
                user=MYSQL_USER,
                password=MYSQL_PASSWORD,
                database=MYSQL_DB,
                cursorclass=pymysql.cursors.DictCursor,
                autocommit=True
            )
        except Exception as e:
            print(f"[DB WARNING] Failed connecting to MySQL VPS at {MYSQL_HOST}: {e}. Falling back to SQLite.")

    # SQLite default
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes tables and seeds initial employees if empty."""
    conn = get_connection()
    cursor = conn.cursor()

    is_sqlite = isinstance(conn, sqlite3.Connection)
    pk_auto = "INTEGER PRIMARY KEY AUTOINCREMENT" if is_sqlite else "INT AUTO_INCREMENT PRIMARY KEY"

    # 0. Admins Table
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS admins (
        admin_id {pk_auto},
        username VARCHAR(64) UNIQUE NOT NULL,
        password_hash VARCHAR(128) NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 1. Employees Table
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS employees (
        emp_id VARCHAR(32) PRIMARY KEY,
        name VARCHAR(128) NOT NULL,
        role VARCHAR(64) DEFAULT 'Team Member',
        department VARCHAR(64) NOT NULL,
        workstation VARCHAR(32) NOT NULL,
        face_enrolled BOOLEAN DEFAULT 0,
        embedding TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Ensure 'role' column exists if upgrading table
    try:
        cursor.execute("ALTER TABLE employees ADD COLUMN role VARCHAR(64) DEFAULT 'Team Member'")
        conn.commit()
    except Exception:
        pass

    # 2. Devices Table
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS devices (
        device_id VARCHAR(64) PRIMARY KEY,
        raspberry_pi_id VARCHAR(64),
        camera_id VARCHAR(32),
        xbee_node_id VARCHAR(32),
        workstation VARCHAR(32),
        status VARCHAR(32) DEFAULT 'offline',
        last_ping TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 3. Work Sessions Table
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS work_sessions (
        session_id {pk_auto},
        emp_id VARCHAR(32) NOT NULL,
        start_time TIMESTAMP,
        end_time TIMESTAMP,
        total_duration_sec FLOAT DEFAULT 0.0
    );
    """)

    # 4. Activity Logs Table
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS activity_logs (
        log_id {pk_auto},
        emp_id VARCHAR(32) NOT NULL,
        device_id VARCHAR(64),
        activity_type VARCHAR(64) NOT NULL,
        start_time TIMESTAMP,
        end_time TIMESTAMP,
        duration_sec FLOAT DEFAULT 0.0,
        confidence FLOAT DEFAULT 0.0
    );
    """)

    # 5. MQTT Logs Table
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS mqtt_logs (
        log_id {pk_auto},
        transmission_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        topic VARCHAR(128) DEFAULT 'smartwork/telemetry',
        node_id VARCHAR(32),
        message_status VARCHAR(32) DEFAULT 'ACK_OK',
        payload TEXT
    );
    """)

    # 6. Legacy XBee Logs Table (kept for compatibility)
    cursor.execute(f"""
    CREATE TABLE IF NOT EXISTS xbee_logs (
        log_id {pk_auto},
        transmission_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        node_id VARCHAR(32),
        message_status VARCHAR(32),
        payload TEXT
    );
    """)

    conn.commit()

    # Seed default admin if none exists
    cursor.execute("SELECT COUNT(*) as cnt FROM admins")
    row = cursor.fetchone()
    admin_count = row["cnt"] if isinstance(row, dict) or hasattr(row, 'keys') else row[0]
    if admin_count == 0:
        default_pwd_hash = hash_password("admin123")
        cursor.execute(
            "INSERT INTO admins (username, password_hash) VALUES (?, ?)",
            ("admin", default_pwd_hash)
        )
        conn.commit()
        print("[DB] Initialized default admin account: admin / admin123")

    # No dummy sample employees - only real registered users are maintained in DB
    conn.commit()
    conn.close()
    _purge_disk_activity_logs()

def verify_admin(username: str, password: str) -> bool:
    """Verifies admin credentials."""
    conn = get_connection()
    cursor = conn.cursor()
    pwd_hash = hash_password(password)
    cursor.execute("SELECT admin_id FROM admins WHERE username = ? AND password_hash = ?", (username, pwd_hash))
    row = cursor.fetchone()
    conn.close()
    return row is not None

def register_employee_face(emp_id: str, name: str, role: str, department: str, workstation: str, embedding: Any) -> bool:
    """Inserts or updates an employee with their name, role, and extracted facial embedding."""
    conn = get_connection()
    cursor = conn.cursor()
    embedding_json = json.dumps(embedding)
    
    cursor.execute("""
    INSERT INTO employees (emp_id, name, role, department, workstation, face_enrolled, embedding)
    VALUES (?, ?, ?, ?, ?, 1, ?)
    ON CONFLICT(emp_id) DO UPDATE SET
        name = excluded.name,
        role = excluded.role,
        department = excluded.department,
        workstation = excluded.workstation,
        face_enrolled = 1,
        embedding = excluded.embedding
    """, (emp_id, name, role, department, workstation, embedding_json))
    
    conn.commit()
    conn.close()
    _purge_disk_activity_logs()
    return True

def delete_employee(emp_id: str) -> bool:
    """
    Deletes an employee and their facial biometric profile from SQLite.
    Returns True if successfully deleted, False if employee was not found.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT emp_id FROM employees WHERE emp_id = ?", (emp_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        return False

    cursor.execute("DELETE FROM employees WHERE emp_id = ?", (emp_id,))
    conn.commit()
    conn.close()
    _purge_disk_activity_logs()
    return True

def get_enrolled_faces_dict() -> Dict[str, Dict[str, Any]]:
    """Returns a dict of all employees who have enrolled face embeddings."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT emp_id, name, role, department, workstation, embedding FROM employees WHERE face_enrolled = 1 AND embedding IS NOT NULL AND emp_id NOT LIKE 'SIM%'")
    rows = cursor.fetchall()
    enrolled = {}
    for r in rows:
        try:
            emb = json.loads(r["embedding"])
            enrolled[r["emp_id"]] = {
                "emp_id": r["emp_id"],
                "name": r["name"],
                "role": r["role"] if "role" in r.keys() else "Team Member",
                "department": r["department"],
                "workstation": r["workstation"],
                "embedding": emb
            }
        except Exception:
            pass
    conn.close()
    return enrolled

# Ephemeral In-Memory Session Store (focus / not-focus data is NEVER persisted to disk)
_SESSION_LOCK = threading.Lock()
SESSION_START_TIME = datetime.datetime.now()
_SESSION_PAUSED = False
_SESSION_ACTIVITY_TOTALS: Dict[str, float] = {
    "Screen-facing (Working)": 0.0,
    "Looking Away (Not Engaged)": 0.0,
    "Possible Interaction (Dialogue)": 0.0,
    "Phone Usage (Distraction)": 0.0,
    "Workstation Absence (Away)": 0.0,
}
_SESSION_EMP_STATS: Dict[str, Dict[str, float]] = {}
_SESSION_DIALOGUE_FLAGS: Dict[str, Dict[str, Any]] = {}
PROLONGED_DIALOGUE_THRESHOLD_SEC = 30.0
_SESSION_RECENT_FEED: deque = deque(maxlen=25)
_LAST_PACKET_TS: Dict[str, float] = {}
_SESSION_SCREEN_SNAPSHOTS: List[Dict[str, Any]] = []
_LAST_SNAPSHOT_TS: float = 0.0
_SESSION_LOG_SEQ = 0
_SESSION_CCTV_STATS: Dict[str, Any] = {
    "frames": 0,
    "working": 0,
    "idle": 0,
    "conversing": 0,
    "phone": 0,
    "categories": {},
    "tracked_person_frames": 0,
    "max_people": 0,
    "interactions": 0,
    "duration_sec": 0.0,
}


def _purge_disk_activity_logs():
    """Ensures no historical focus/not-focus activity logs remain on disk."""
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM activity_logs")
        conn.commit()
        conn.close()
    except Exception:
        pass


def log_telemetry_packet(data: Dict[str, Any]):
    """Records incoming telemetry in ephemeral memory only (no disk storage of focus/not-focus)."""
    global _SESSION_LOG_SEQ
    now = datetime.datetime.now()
    now_ts = now.timestamp()
    emp_id = data.get("emp_id", "Unknown")
    emp_name = data.get("emp_name", emp_id)
    node_id = data.get("node_id", "pi-node-01")
    ws_id = data.get("workstation_id", "")
    state = data.get("activity_state", "Screen-facing (Working)")
    conf = float(data.get("confidence", 0.95))

    pkt_key = f"{ws_id}:{node_id}:{emp_id}"
    raw_duration = data.get("duration_stats", {}).get(state)
    with _SESSION_LOCK:
        if _SESSION_PAUSED:
            _LAST_PACKET_TS[pkt_key] = now_ts
            return
        prev_ts = _LAST_PACKET_TS.get(pkt_key)
        _LAST_PACKET_TS[pkt_key] = now_ts

    if raw_duration is not None and 0.05 <= float(raw_duration) <= 10.0:
        duration = float(raw_duration)
    elif prev_ts is not None:
        duration = round(max(0.1, min(10.0, now_ts - prev_ts)), 2)
    else:
        duration = 0.8

    # Normalize state bucket for summary totals
    if "Screen-facing" in state:
        bucket = "Screen-facing (Working)"
    elif "Phone" in state or "Doomscrolling" in state:
        bucket = "Phone Usage (Distraction)"
    elif "Dialogue" in state or "Conversing" in state or "Chit-Chat" in state or "Interaction" in state:
        bucket = "Possible Interaction (Dialogue)"
    elif "Looking Away" in state or "Not Engaged" in state or "Smiling" in state or "Distracted" in state or "Slouching" in state:
        bucket = "Looking Away (Not Engaged)"
    elif "Absence" in state or "Away" in state:
        bucket = "Workstation Absence (Away)"
    else:
        bucket = "Looking Away (Not Engaged)"

    is_cctv = (data.get("camera_mode") == "cctv")

    with _SESSION_LOCK:
        if not is_cctv:
            _SESSION_ACTIVITY_TOTALS[bucket] = _SESSION_ACTIVITY_TOTALS.get(bucket, 0.0) + duration

            if emp_id and emp_id != "Unknown":
                emp_bucket = _SESSION_EMP_STATS.setdefault(emp_id, {
                    "work_sec": 0.0,
                    "idle_sec": 0.0,
                    "chat_sec": 0.0,
                    "absent_sec": 0.0,
                    "total_sec": 0.0,
                })
                if bucket == "Screen-facing (Working)":
                    emp_bucket["work_sec"] += duration
                elif bucket == "Possible Interaction (Dialogue)":
                    emp_bucket["chat_sec"] += duration
                elif bucket == "Workstation Absence (Away)":
                    emp_bucket["absent_sec"] += duration
                else:
                    emp_bucket["idle_sec"] += duration
                emp_bucket["total_sec"] += duration

        _SESSION_LOG_SEQ += 1
        _SESSION_RECENT_FEED.appendleft({
            "log_id": _SESSION_LOG_SEQ,
            "emp_id": emp_id,
            "emp_name": emp_name,
            "device_id": node_id,
            "activity_type": state,
            "duration_sec": duration,
            "confidence": conf,
            "start_time": now.strftime("%Y-%m-%d %H:%M:%S"),
        })

    # Keep device online status updated (no personal focus history stored)
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
        UPDATE devices SET last_ping = CURRENT_TIMESTAMP, status = 'online' WHERE device_id = ?
        """, (node_id,))
        conn.commit()
        conn.close()
    except Exception:
        pass


def reset_session():
    """Clears all in-memory session focus/not-focus data and purges any disk activity logs."""
    global SESSION_START_TIME, _SESSION_LOG_SEQ, _LAST_SNAPSHOT_TS, _SESSION_PAUSED
    with _SESSION_LOCK:
        SESSION_START_TIME = datetime.datetime.now()
        _SESSION_PAUSED = False
        for k in _SESSION_ACTIVITY_TOTALS:
            _SESSION_ACTIVITY_TOTALS[k] = 0.0
        _SESSION_EMP_STATS.clear()
        _SESSION_DIALOGUE_FLAGS.clear()
        _SESSION_RECENT_FEED.clear()
        _LAST_PACKET_TS.clear()
        _SESSION_SCREEN_SNAPSHOTS.clear()
        _LAST_SNAPSHOT_TS = 0.0
        _SESSION_LOG_SEQ = 0
        for k in _SESSION_CCTV_STATS:
            if k == "categories":
                _SESSION_CCTV_STATS[k] = {}
            elif k == "duration_sec":
                _SESSION_CCTV_STATS[k] = 0.0
            else:
                _SESSION_CCTV_STATS[k] = 0
    _purge_disk_activity_logs()
    return SESSION_START_TIME.isoformat()


def set_session_paused(paused: Optional[bool] = None) -> bool:
    """Pauses, resumes, or toggles ephemeral session recording without clearing data."""
    global _SESSION_PAUSED
    with _SESSION_LOCK:
        if paused is None:
            _SESSION_PAUSED = not _SESSION_PAUSED
        else:
            _SESSION_PAUSED = bool(paused)
        # Clear packet timestamps so the paused gap is not counted as elapsed duration on resume
        _LAST_PACKET_TS.clear()
        return _SESSION_PAUSED


def is_session_paused() -> bool:
    with _SESSION_LOCK:
        return bool(_SESSION_PAUSED)


def log_cctv_scene(
    cctv_persons: List[Dict[str, Any]],
    cctv_interactions: Optional[List[Dict[str, Any]]] = None,
    duration_sec: float = 0.0
):
    """Records per-frame anonymous crowd activity counts for the active CCTV session."""
    working = 0
    idle = 0
    conversing = 0
    phone = 0
    frame_categories: Dict[str, int] = {}

    for p in cctv_persons or []:
        st = p.get("activity_state", "")
        if p.get("has_phone") or "Phone" in st or "Doomscrolling" in st:
            phone += 1
            cat = "Phone Usage"
        elif "Speaking" in st or "Dialogue" in st or "Conversing" in st or "Chit-Chat" in st:
            conversing += 1
            cat = "Dialogue / Conversing"
        elif "Reading" in st or "Book" in st or "Writing" in st:
            cat = "Reading / Writing"
        elif "Away" in st or "Idle" in st or "Slouching" in st:
            idle += 1
            cat = "Looking Away / Idle"
        elif "Screen-facing" in st:
            working += 1
            cat = "Screen-facing"
        else:
            cat = "Desk Activity (Other)"
        frame_categories[cat] = frame_categories.get(cat, 0) + 1

    interactions_count = len(cctv_interactions or [])
    people_count = len(cctv_persons or [])

    with _SESSION_LOCK:
        if _SESSION_PAUSED:
            return
        _SESSION_CCTV_STATS["frames"] += 1
        _SESSION_CCTV_STATS["working"] += working
        _SESSION_CCTV_STATS["idle"] += idle
        _SESSION_CCTV_STATS["conversing"] += conversing
        _SESSION_CCTV_STATS["phone"] += phone
        cats = _SESSION_CCTV_STATS.setdefault("categories", {})
        for cat, cnt in frame_categories.items():
            cats[cat] = int(cats.get(cat, 0)) + cnt
        _SESSION_CCTV_STATS["tracked_person_frames"] += people_count
        if people_count > _SESSION_CCTV_STATS["max_people"]:
            _SESSION_CCTV_STATS["max_people"] = people_count
        _SESSION_CCTV_STATS["interactions"] += interactions_count
        _SESSION_CCTV_STATS["duration_sec"] += max(0.0, float(duration_sec))


def get_cctv_session_summary() -> Optional[Dict[str, Any]]:
    """Returns aggregated CCTV crowd activity percentages for the active session, or None if inactive."""
    with _SESSION_LOCK:
        frames = int(_SESSION_CCTV_STATS["frames"])
        if frames == 0:
            return None
        working = int(_SESSION_CCTV_STATS["working"])
        idle = int(_SESSION_CCTV_STATS["idle"])
        conversing = int(_SESSION_CCTV_STATS["conversing"])
        phone = int(_SESSION_CCTV_STATS["phone"])
        cats_copy = {k: int(v) for k, v in (_SESSION_CCTV_STATS.get("categories") or {}).items() if int(v) > 0}
        max_people = int(_SESSION_CCTV_STATS["max_people"])
        interactions = int(_SESSION_CCTV_STATS["interactions"])
        duration_sec = round(float(_SESSION_CCTV_STATS["duration_sec"]), 1)

    cat_total = sum(cats_copy.values())
    categories_pct = {
        k: round((v / cat_total) * 100.0, 1)
        for k, v in sorted(cats_copy.items(), key=lambda kv: kv[1], reverse=True)
    } if cat_total > 0 else {}

    total = working + idle + conversing + phone
    if total > 0:
        working_pct = round((working / total) * 100.0, 1)
        idle_pct = round((idle / total) * 100.0, 1)
        conversing_pct = round((conversing / total) * 100.0, 1)
        phone_pct = round((phone / total) * 100.0, 1)
    else:
        working_pct = idle_pct = conversing_pct = phone_pct = 0.0

    return {
        "frames": frames,
        "categories": categories_pct,
        "working_pct": working_pct,
        "idle_pct": idle_pct,
        "conversing_pct": conversing_pct,
        "phone_pct": phone_pct,
        "max_people": max_people,
        "interactions": interactions,
        "duration_sec": duration_sec,
    }


def has_workstation_session_data() -> bool:
    """Returns True if any non-CCTV workstation telemetry was recorded in the current session."""
    with _SESSION_LOCK:
        total_ws_sec = sum(_SESSION_ACTIVITY_TOTALS.values())
        has_emp = any(float(s.get("total_sec", 0.0)) > 0.0 for s in _SESSION_EMP_STATS.values())
    return total_ws_sec > 0.0 or has_emp


def maybe_store_screen_snapshot(
    frame: Any,
    laptop_boxes: List[List[int]],
    worker_label: str = "Worker",
    interval_sec: float = 20.0,
    max_snapshots: int = 6
) -> bool:
    """
    Periodically crops the visible monitor/laptop region into ephemeral memory
    while a user is Screen-facing (never written to disk).
    """
    global _LAST_SNAPSHOT_TS
    if frame is None or not laptop_boxes:
        return False

    import time
    import cv2

    now_ts = time.time()
    with _SESSION_LOCK:
        if _SESSION_PAUSED:
            return False
        if len(_SESSION_SCREEN_SNAPSHOTS) >= max_snapshots:
            return False
        if (now_ts - _LAST_SNAPSHOT_TS) < interval_sec:
            return False

        # Pick the largest visible monitor/laptop box
        x, y, w, h = max(laptop_boxes, key=lambda b: b[2] * b[3])
        fh, fw = frame.shape[:2]
        pad_x = int(w * 0.08)
        pad_y = int(h * 0.08)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(fw, x + w + pad_x)
        y2 = min(fh, y + h + pad_y)
        if x2 <= x1 or y2 <= y1:
            return False

        crop = frame[y1:y2, x1:x2]
        ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return False

        _LAST_SNAPSHOT_TS = now_ts
        idx = len(_SESSION_SCREEN_SNAPSHOTS) + 1
        ts_str = datetime.datetime.now().strftime("%H%M%S")
        _SESSION_SCREEN_SNAPSHOTS.append({
            "filename": f"screen_snapshot_{idx}_{ts_str}.jpg",
            "label": f"{worker_label} ({datetime.datetime.now().strftime('%H:%M:%S')})",
            "jpeg_bytes": buf.tobytes(),
        })
        return True


def get_session_screen_snapshots() -> List[Dict[str, Any]]:
    with _SESSION_LOCK:
        return list(_SESSION_SCREEN_SNAPSHOTS)


def set_dialogue_flag(
    emp_id: str,
    is_chit_chat: Optional[bool],
    flagged_by: str = "Supervisor",
    note: str = ""
) -> Dict[str, Any]:
    """Sets or clears the supervisor flag on whether an employee's dialogue is chit-chat or work-related."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _SESSION_LOCK:
        if is_chit_chat is None:
            _SESSION_DIALOGUE_FLAGS.pop(emp_id, None)
            return {"emp_id": emp_id, "flag": None, "flagged_by": flagged_by, "flagged_at": now_str, "note": ""}
        flag_val = "chit_chat" if is_chit_chat else "not_chit_chat"
        entry = {
            "emp_id": emp_id,
            "flag": flag_val,
            "flagged_by": flagged_by,
            "flagged_at": now_str,
            "note": (note or "").strip(),
        }
        _SESSION_DIALOGUE_FLAGS[emp_id] = entry
        return dict(entry)


def get_employee_dialogue_status(emp_id: str) -> Dict[str, Any]:
    """Returns current dialogue seconds, prolonged status, and supervisor flag for an employee."""
    with _SESSION_LOCK:
        stats = _SESSION_EMP_STATS.get(emp_id, {})
        chat_sec = float(stats.get("chat_sec", 0.0))
        flag_info = dict(_SESSION_DIALOGUE_FLAGS.get(emp_id, {}))
    return {
        "chat_sec": round(chat_sec, 1),
        "prolonged_dialogue": chat_sec >= PROLONGED_DIALOGUE_THRESHOLD_SEC,
        "dialogue_flag": flag_info.get("flag"),
        "dialogue_flagged_at": flag_info.get("flagged_at"),
    }


def get_dashboard_summary():
    """Computes live session statistics from in-memory ephemeral telemetry (never stored on disk)."""
    with _SESSION_LOCK:
        activity_totals = dict(_SESSION_ACTIVITY_TOTALS)
        emp_stats_copy = {k: dict(v) for k, v in _SESSION_EMP_STATS.items()}
        dialogue_flags_copy = {k: dict(v) for k, v in _SESSION_DIALOGUE_FLAGS.items()}
        recent_feed = list(_SESSION_RECENT_FEED)[:15]
        session_start_iso = SESSION_START_TIME.isoformat()
        session_paused = bool(_SESSION_PAUSED)

    total_time = sum(activity_totals.values())
    percentages = {
        k: (v / total_time * 100.0) if total_time > 0 else 0.0
        for k, v in activity_totals.items()
    }

    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
    SELECT emp_id, name, COALESCE(role, 'Team Member') as role, department, workstation
    FROM employees
    """)
    emp_rows = cursor.fetchall()
    conn.close()

    leaderboard = []
    for er in emp_rows:
        eid = er["emp_id"]
        stats = emp_stats_copy.get(eid, {})
        work_sec = float(stats.get("work_sec", 0.0))
        idle_sec = float(stats.get("idle_sec", 0.0))
        chat_sec = float(stats.get("chat_sec", 0.0))
        absent_sec = float(stats.get("absent_sec", 0.0))
        total = float(stats.get("total_sec", 0.0))

        active_desk_time = work_sec + idle_sec + chat_sec
        flag_info = dialogue_flags_copy.get(eid, {})
        dialogue_flag = flag_info.get("flag")
        prolonged_dialogue = chat_sec >= PROLONGED_DIALOGUE_THRESHOLD_SEC

        effective_work_sec = work_sec + (chat_sec if dialogue_flag == "not_chit_chat" else 0.0)
        productivity_score = (effective_work_sec / active_desk_time * 100.0) if active_desk_time > 0 else 0.0
        non_focus_sec = idle_sec + (0.0 if dialogue_flag == "not_chit_chat" else chat_sec)

        if dialogue_flag == "chit_chat":
            status_tag = "Flagged: Chit-Chat"
            status_color = "danger"
        elif dialogue_flag == "not_chit_chat":
            status_tag = "Work-Related Dialogue"
            status_color = "success"
        elif productivity_score >= 75.0:
            status_tag = "Highly Productive"
            status_color = "success"
        elif productivity_score >= 50.0:
            status_tag = "Moderate Focus"
            status_color = "warning"
        elif total == 0:
            status_tag = "No Data Yet"
            status_color = "neutral"
        else:
            status_tag = "Needs Review / Dialogue"
            status_color = "danger"

        leaderboard.append({
            "emp_id": eid,
            "name": er["name"],
            "role": er["role"] if "role" in er.keys() else "Team Member",
            "department": er["department"],
            "workstation": er["workstation"],
            "work_hours": f"{work_sec / 3600.0:.1f}h",
            "idle_hours": f"{idle_sec / 3600.0:.1f}h",
            "chat_hours": f"{chat_sec / 3600.0:.1f}h",
            "chat_sec": round(chat_sec, 1),
            "prolonged_dialogue": prolonged_dialogue,
            "dialogue_flag": dialogue_flag,
            "dialogue_flagged_at": flag_info.get("flagged_at"),
            "absent_hours": f"{absent_sec / 3600.0:.1f}h",
            "work_minutes": round(work_sec / 60.0, 1),
            "not_focus_minutes": round(non_focus_sec / 60.0, 1),
            "productivity_score": round(productivity_score, 1),
            "status_tag": status_tag,
            "status_color": status_color
        })

    leaderboard.sort(key=lambda x: x["productivity_score"], reverse=True)
    prolonged_alerts = [
        {
            "emp_id": item["emp_id"],
            "name": item["name"],
            "workstation": item["workstation"],
            "chat_sec": item["chat_sec"],
            "dialogue_flag": item["dialogue_flag"],
            "dialogue_flagged_at": item["dialogue_flagged_at"],
        }
        for item in leaderboard if item["prolonged_dialogue"] or item["dialogue_flag"] is not None
    ]

    return {
        "session_start": session_start_iso,
        "session_paused": session_paused,
        "total_monitored_hours": f"{total_time / 3600.0:.1f}h",
        "total_monitored_seconds": round(total_time, 1),
        "activity_totals_hours": {k: f"{v / 3600.0:.1f}h" for k, v in activity_totals.items()},
        "percentages": {k: round(v, 1) for k, v in percentages.items()},
        "leaderboard": leaderboard,
        "prolonged_dialogue_alerts": prolonged_alerts,
        "dialogue_threshold_sec": PROLONGED_DIALOGUE_THRESHOLD_SEC,
        "recent_feed": recent_feed
    }
