"""
SmartWork AI - Central Station Server & API
FastAPI backend powering:
  - Admin Authentication
  - Workstation Kiosk View (Webcam Face Registration & Live CV)
  - Laptop View (Manager Command Center & Telemetry Dashboard)
  - SQLite Database integration & WebSocket broadcaster
"""

import os
import sys
import json
import time
import uuid
import base64
import asyncio
import datetime
import threading
import cv2
import numpy as np
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect, HTTPException, Response, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from edge_device.face_engine import FaceEngine
from edge_device.activity_analyzer import ActivityAnalyzer
from server.database import (
    init_db, get_connection, log_telemetry_packet, get_dashboard_summary,
    verify_admin, register_employee_face, delete_employee, get_enrolled_faces_dict, reset_session,
    maybe_store_screen_snapshot, get_session_screen_snapshots,
    set_dialogue_flag, get_employee_dialogue_status,
    log_cctv_scene, get_cctv_session_summary, has_workstation_session_data,
    set_session_paused, is_session_paused
)
from server.email_service import send_session_report_email, send_cctv_alert_email
from server.mqtt_service import mqtt_service, MQTT_BROKER, MQTT_TOPIC_TELEMETRY
from server.cctv_track_logger import get_cctv_track_logger

app = FastAPI(title="SmartWork AI - Central Monitoring Station", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

base_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(base_dir, "static")
templates_dir = os.path.join(base_dir, "templates")

app.mount("/static", StaticFiles(directory=static_dir), name="static")
simulation_dir = os.path.join(os.path.dirname(base_dir), "simulation")
if os.path.isdir(simulation_dir):
    app.mount("/simulation-media", StaticFiles(directory=simulation_dir), name="simulation-media")
templates = Jinja2Templates(directory=templates_dir)

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(os.path.join(static_dir, "favicon.ico"))

# Global models
face_engine: Optional[FaceEngine] = None
activity_analyzer: Optional[ActivityAnalyzer] = None
object_detector = None

def get_face_engine() -> FaceEngine:
    global face_engine
    if face_engine is None:
        face_engine = FaceEngine()
        reload_enrolled_faces()
    return face_engine

def get_activity_analyzer() -> ActivityAnalyzer:
    global activity_analyzer
    if activity_analyzer is None:
        activity_analyzer = ActivityAnalyzer()
    return activity_analyzer

def get_object_detector():
    global object_detector
    if object_detector is None:
        from edge_device.object_detector import WorkstationObjectDetector
        object_detector = WorkstationObjectDetector()
    return object_detector

def reload_enrolled_faces():
    global face_engine
    if face_engine is not None:
        enrolled = get_enrolled_faces_dict()
        face_engine.enrolled_faces.clear()
        for emp_id, data in enrolled.items():
            face_engine.register_embedding(emp_id, data["embedding"])
        print(f"[SERVER] Reloaded {len(enrolled)} enrolled face profiles into FaceEngine.")

# Initialize database and models on startup
@app.on_event("startup")
async def startup_event():
    init_db()
    if os.getenv("SMARTWORK_LAZY_MODELS", "").strip() != "1":
        get_face_engine()
        get_activity_analyzer()
        get_object_detector()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.get_event_loop()
    mqtt_service.start(
        event_loop=loop,
        on_telemetry_callback=on_mqtt_telemetry,
        on_overlay_callback=on_mqtt_overlay,
    )
    print(f"[SERVER] SmartWork AI backend running. SQLite, AI models, and MQTT Broker ({MQTT_BROKER}) active.")
    print("[SMARTWORK] Frontend: Laptop | AI Models: Waiting for Raspberry Pi (Laptop fallback ready)")

async def on_mqtt_telemetry(data: dict):
    """Callback when a telemetry packet is received via MQTT."""
    global _EDGE_INFER_URL
    node_id = str(data.get("node_id", "mqtt-node"))
    pi_ip = str(data.get("pi_ip") or "").strip()
    infer_port = int(data.get("infer_port") or 8082)
    if node_id.startswith("pi-"):
        if pi_ip and pi_ip not in ("unknown", "127.0.0.1", "::1"):
            with _EDGE_FRAME_LOCK:
                _EDGE_INFER_URL = f"http://{pi_ip}:{infer_port}"
        if not (_LAST_RUNTIME_BANNER or "").startswith("Raspberry Pi"):
            host_tag = f" @ {pi_ip}" if pi_ip else ""
            _log_runtime_location(f"Raspberry Pi ({node_id}{host_tag} via MQTT)")
    ws_id = data.get("workstation_id", "WS-01")
    emp_id = data.get("emp_id", "Unknown")
    emp_name = data.get("emp_name")
    emp_role = data.get("emp_role")

    if not emp_name or emp_name == "Unknown":
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT name, role FROM employees WHERE emp_id = ?", (emp_id,))
        row = cur.fetchone()
        if row:
            emp_name = row["name"]
            emp_role = row["role"] if "role" in row.keys() else "Team Member"
        else:
            emp_name = emp_id
            emp_role = "Team Member"
        conn.close()

    live_telemetry_cache[ws_id] = {
        "workstation_id": ws_id,
        "node_id": node_id,
        "emp_id": emp_id,
        "emp_name": emp_name,
        "emp_role": emp_role,
        "activity_state": data.get("activity_state", "Screen-facing (Working)"),
        "confidence": float(data.get("confidence", 0.95)),
        "duration_stats": data.get("duration_stats"),
        "percentages": data.get("percentages"),
        "head_pose": data.get("head_pose"),
        "has_laptop": bool(data.get("has_laptop", False)),
        "camera_mode": data.get("camera_mode", "auto"),
        "last_update": time.time(),
        "status": "online"
    }

    alert_triggered = None
    if (data.get("camera_mode") or "auto") != "cctv":
        alert_triggered = _maybe_trigger_workstation_live_alerts(
            workstation_id=ws_id,
            emp_id=emp_id,
            emp_name=emp_name,
            activity_state=live_telemetry_cache[ws_id]["activity_state"],
            confidence=live_telemetry_cache[ws_id]["confidence"],
            node_id=node_id,
        )

    # Broadcast to Laptop View via WebSocket
    await broadcast_ws({
        "type": "telemetry_update",
        "workstation": live_telemetry_cache[ws_id],
        "workstations": get_registered_workstations(),
        "alert_triggered": alert_triggered,
    })

async def on_mqtt_overlay(data: dict):
    """Callback when live AI overlay boxes/labels arrive via MQTT."""
    pi_ip = str(data.get("pi_ip") or "").strip() or "unknown"
    await _apply_edge_overlay(data, source_ip=pi_ip, transport="MQTT")

# Connected WebSocket clients for real-time dashboard live updates
active_connections: List[WebSocket] = []

async def broadcast_ws(message: dict):
    for ws in list(active_connections):
        try:
            await ws.send_json(message)
        except Exception:
            if ws in active_connections:
                active_connections.remove(ws)

# Live active telemetry cache - keyed by workstation_id or emp_id
live_telemetry_cache: Dict[str, Dict] = {}
# Workstation worker persistence cache - maintains employee identity when viewed from side/profile/back
workstation_active_worker: Dict[str, Dict] = {}
# Per-workstation last analyzed frame timestamp for wall-clock elapsed duration tracking
last_frame_timestamps: Dict[str, float] = {}

def get_registered_workstations() -> List[Dict]:
    """
    Dynamically generates the Fleet Grid exclusively for registered employees.
    If an employee is registered, their station card appears here.
    If a new user is enrolled, they automatically appear in the fleet grid.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT emp_id, name, COALESCE(role, 'Team Member') as role, department, workstation FROM employees ORDER BY emp_id ASC")
    employees = cur.fetchall()
    conn.close()

    now = time.time()
    workstations = []

    for emp in employees:
        ws_id = emp["workstation"] or f"WS-0{len(workstations) + 1}"
        emp_id = emp["emp_id"]

        # Check for live telemetry
        live_data = live_telemetry_cache.get(ws_id) or live_telemetry_cache.get(emp_id)

        is_online = False
        activity_state = "Standby (Idle Desk)"
        confidence = 0.0
        last_update = 0
        node_id = f"node-{ws_id.lower()}"

        if live_data:
            last_update = live_data.get("last_update", 0)
            if (now - last_update) <= 12.0:
                is_online = True
                activity_state = live_data.get("activity_state", "Screen-facing (Working)")
                confidence = float(live_data.get("confidence", 0.95))
                node_id = live_data.get("node_id", node_id)

        dialogue_info = get_employee_dialogue_status(emp_id)
        workstations.append({
            "workstation_id": ws_id,
            "node_id": node_id,
            "emp_id": emp_id,
            "emp_name": emp["name"],
            "emp_role": emp["role"],
            "department": emp["department"],
            "activity_state": activity_state,
            "confidence": confidence,
            "last_update": last_update,
            "status": "online" if is_online else "offline",
            "chat_sec": dialogue_info["chat_sec"],
            "prolonged_dialogue": dialogue_info["prolonged_dialogue"],
            "dialogue_flag": dialogue_info["dialogue_flag"]
        })

    return workstations

# --- Authentication Helpers ---
def is_admin_authenticated(request: Request) -> bool:
    return request.cookies.get("smartwork_session") == "admin"

class LoginRequest(BaseModel):
    username: str
    password: str

class FirebaseLoginRequest(BaseModel):
    id_token: str
    gmail_access_token: Optional[str] = None

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    if is_admin_authenticated(request):
        return RedirectResponse(url="/", status_code=302)
    firebase_config = {
        "apiKey": os.getenv("FIREBASE_WEB_API_KEY", "").strip(),
        "authDomain": os.getenv("FIREBASE_AUTH_DOMAIN", "").strip(),
        "projectId": os.getenv("FIREBASE_PROJECT_ID", "").strip(),
    }
    return templates.TemplateResponse("login.html", {
        "request": request,
        "firebase_config": firebase_config,
        "firebase_enabled": bool(firebase_config["apiKey"] and firebase_config["projectId"]),
    })

@app.post("/api/auth/login")
async def api_login(req: LoginRequest, response: Response):
    if verify_admin(req.username, req.password):
        response.set_cookie(
            key="smartwork_session",
            value="admin",
            max_age=86400 * 7,
            httponly=True,
            samesite="lax"
        )
        default_email = os.getenv("ADMIN_EMAIL", "").strip()
        if default_email:
            response.set_cookie(key="smartwork_admin_email", value=default_email, max_age=86400 * 7, httponly=True, samesite="lax")
        return {"success": True, "redirect": "/"}
    return JSONResponse({"success": False, "error": "Invalid username or password. (Default: admin / admin123)"}, status_code=401)

@app.post("/api/auth/firebase-login")
async def api_firebase_login(req: FirebaseLoginRequest, response: Response):
    import requests as http_requests
    api_key = os.getenv("FIREBASE_WEB_API_KEY", "").strip()
    if not api_key:
        return JSONResponse({"success": False, "error": "Firebase is not configured on the server (.env FIREBASE_WEB_API_KEY)."}, status_code=400)
    try:
        resp = http_requests.post(
            f"https://identitytoolkit.googleapis.com/v1/accounts:lookup?key={api_key}",
            json={"idToken": req.id_token},
            timeout=10,
        )
        data = resp.json()
        users = data.get("users", [])
        if resp.status_code != 200 or not users:
            return JSONResponse({"success": False, "error": "Invalid Firebase token."}, status_code=401)
        verified_email = users[0].get("email", "")
        response.set_cookie(key="smartwork_session", value="admin", max_age=86400 * 7, httponly=True, samesite="lax")
        if verified_email:
            response.set_cookie(key="smartwork_admin_email", value=verified_email, max_age=86400 * 7, httponly=True, samesite="lax")
        if req.gmail_access_token:
            response.set_cookie(key="smartwork_gmail_token", value=req.gmail_access_token, max_age=3600, httponly=True, samesite="lax")
        return {"success": True, "email": verified_email, "redirect": "/"}
    except Exception as exc:
        return JSONResponse({"success": False, "error": f"Firebase verification error: {exc}"}, status_code=500)

@app.get("/logout")
async def logout(response: Response):
    res = RedirectResponse(url="/login", status_code=302)
    res.delete_cookie("smartwork_session")
    res.delete_cookie("smartwork_admin_email")
    res.delete_cookie("smartwork_gmail_token")
    return res

# --- Main Views ---
@app.get("/", response_class=HTMLResponse)
async def hub_page(request: Request):
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=302)
    return templates.TemplateResponse("home.html", {"request": request, "admin_user": "admin"})

@app.get("/dashboard", response_class=HTMLResponse)
async def laptop_view_page(request: Request):
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=302)
    admin_email = request.cookies.get("smartwork_admin_email") or os.getenv("ADMIN_EMAIL", "").strip()
    return templates.TemplateResponse("index.html", {"request": request, "view_name": "Laptop View", "admin_email": admin_email})

@app.get("/directory", response_class=HTMLResponse)
async def directory_page(request: Request):
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=302)
    admin_email = request.cookies.get("smartwork_admin_email") or os.getenv("ADMIN_EMAIL", "").strip()
    return templates.TemplateResponse("directory.html", {"request": request, "admin_email": admin_email})

@app.get("/simulation", response_class=HTMLResponse)
async def simulation_page(request: Request):
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=302)
    admin_email = request.cookies.get("smartwork_admin_email") or os.getenv("ADMIN_EMAIL", "").strip()
    crops_dir = os.path.join(os.path.dirname(base_dir), "simulation", "crops")
    sim_people = []
    if os.path.isdir(crops_dir):
        for fname in sorted(os.listdir(crops_dir)):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                eid = os.path.splitext(fname)[0]
                idx_num = int(eid.replace("SIM", "")) if eid.startswith("SIM") and eid[3:].isdigit() else len(sim_people) + 1
                sim_people.append({
                    "emp_id": eid,
                    "name": f"Person {idx_num}",
                    "img_url": f"/simulation-media/crops/{fname}",
                })
    sim_dir = os.path.join(os.path.dirname(base_dir), "simulation")
    sim_videos = []
    if os.path.isdir(sim_dir):
        for fname in sorted(os.listdir(sim_dir)):
            if fname.lower().endswith(".mp4"):
                sim_videos.append(fname)
    default_video = f"/simulation-media/{sim_videos[0]}" if sim_videos else ""
    return templates.TemplateResponse("simulation.html", {
        "request": request,
        "admin_email": admin_email,
        "sim_people": sim_people,
        "sim_videos": sim_videos,
        "default_video": default_video,
        "has_video": bool(sim_videos),
    })

@app.get("/kiosk", response_class=HTMLResponse)
async def kiosk_view_page(request: Request):
    if not is_admin_authenticated(request):
        return RedirectResponse(url="/login", status_code=302)
    return templates.TemplateResponse("kiosk.html", {"request": request})

# --- Kiosk Face Registration & Live CV Endpoints ---
class KioskRegisterRequest(BaseModel):
    emp_id: str
    name: str
    role: str
    department: str = "General"
    workstation: str = "WS-01"
    image_base64: Optional[str] = None
    images: Optional[Dict[str, str]] = None  # Multi-angle: {"front": base64, "left": base64, "right": base64, "top": base64, "bottom": base64}

@app.post("/api/kiosk/register-face")
async def kiosk_register_face(req: KioskRegisterRequest):
    try:
        images_to_process: Dict[str, str] = {}
        if req.images and isinstance(req.images, dict):
            images_to_process = {k: v for k, v in req.images.items() if v}
        elif req.image_base64:
            images_to_process = {"front": req.image_base64}

        if not images_to_process:
            return JSONResponse({"success": False, "error": "No face image provided for enrollment."}, status_code=400)

        engine = get_face_engine()
        angle_embeddings: Dict[str, List[float]] = {}
        primary_bbox = None
        detected_angles: List[str] = []

        # Order angles: evaluate front first for primary checks
        ordered_angles = ["front"] + [k for k in images_to_process.keys() if k != "front"]

        for angle in ordered_angles:
            if angle not in images_to_process:
                continue
            img_data = images_to_process[angle]
            if not img_data:
                continue

            if "," in img_data:
                img_data = img_data.split(",")[1]
            try:
                raw_bytes = base64.b64decode(img_data)
                nparr = np.frombuffer(raw_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception:
                frame = None

            if frame is None:
                if angle == "front":
                    return JSONResponse({"success": False, "error": f"Invalid camera frame received for {angle} view."}, status_code=400)
                continue

            faces = engine.detect_faces(frame)
            if not faces:
                if angle == "front":
                    return JSONResponse({
                        "success": False,
                        "error": "No face detected in the front camera view. Please align face in the center and look directly at camera."
                    }, status_code=400)
                continue

            # Pick largest face
            faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
            primary_face = faces[0]
            fh_img, fw_img = frame.shape[:2]
            fx, fy, fw, fh = primary_face["bbox"]
            fcx = fx + fw / 2.0
            fcy = fy + fh / 2.0

            # Closeness check: face must be close enough to fill the center oval
            if fh < fh_img * 0.22:
                if angle == "front":
                    return JSONResponse({
                        "success": False,
                        "error": "Face is too far from the camera. Please move closer so your face fills the center oval."
                    }, status_code=400)
                continue

            # Center-oval check: face center must lie within the framing oval
            norm_dx = (fcx - fw_img / 2.0) / max(1.0, fw_img * 0.24)
            norm_dy = (fcy - fh_img / 2.0) / max(1.0, fh_img * 0.34)
            if (norm_dx * norm_dx + norm_dy * norm_dy) > 1.0:
                if angle == "front":
                    return JSONResponse({
                        "success": False,
                        "error": "Face is not centered in the circle. Please align your face inside the center framing oval."
                    }, status_code=400)
                continue

            if primary_bbox is None:
                primary_bbox = primary_face["bbox"]

            # Extract 128-D SFace embedding
            feature = engine.extract_feature(frame, primary_face["raw_face"])
            emb = feature.flatten().tolist()
            angle_embeddings[angle] = emb
            detected_angles.append(angle)

            # Check duplicate face match against existing enrolled profiles (skip self if updating)
            # 52% SFace cosine similarity: allows distinct people (~40%) while catching same-person re-enrollment.
            DUPLICATE_SIMILARITY_THRESHOLD = 0.52
            matched_emp_id, match_score = engine.identify_face(feature)
            if matched_emp_id != "Unknown" and matched_emp_id != req.emp_id and match_score >= DUPLICATE_SIMILARITY_THRESHOLD:
                conn = get_connection()
                cur = conn.cursor()
                cur.execute("SELECT name, workstation, role FROM employees WHERE emp_id = ?", (matched_emp_id,))
                matched_row = cur.fetchone()
                conn.close()
                existing_name = matched_row["name"] if matched_row else matched_emp_id
                existing_ws = matched_row["workstation"] if matched_row else "WS-01"

                return JSONResponse({
                    "success": False,
                    "error": f"Duplicate Face Detected: Face matches existing employee '{existing_name}' (ID: {matched_emp_id} on {existing_ws}) with {(match_score * 100):.1f}% biometric similarity.",
                    "duplicate": True,
                    "matched_emp_id": matched_emp_id,
                    "matched_name": existing_name,
                    "matched_workstation": existing_ws,
                    "similarity": round(float(match_score * 100), 1)
                }, status_code=409)

        if not angle_embeddings:
            return JSONResponse({
                "success": False,
                "error": "Failed to extract facial embeddings from any provided angle."
            }, status_code=400)

        # Store multi-angle dictionary in SQLite
        final_embedding = angle_embeddings

        # Save to SQLite database
        register_employee_face(
            emp_id=req.emp_id,
            name=req.name,
            role=req.role,
            department=req.department,
            workstation=req.workstation,
            embedding=final_embedding
        )

        # Reload engine embeddings
        reload_enrolled_faces()

        # Update cache for this workstation
        live_telemetry_cache[req.workstation] = {
            "workstation_id": req.workstation,
            "node_id": f"node-{req.workstation.lower()}",
            "emp_id": req.emp_id,
            "emp_name": req.name,
            "emp_role": req.role,
            "activity_state": "Enrolled (Standby)",
            "confidence": 0.95,
            "last_update": time.time(),
            "status": "online"
        }

        # Broadcast newly registered employee to all open dashboards!
        await broadcast_ws({
            "type": "telemetry_update",
            "workstations": get_registered_workstations()
        })

        angle_summary = ", ".join(detected_angles)
        return {
            "success": True,
            "message": f"Successfully enrolled multi-angle face profile for {req.name} ({req.role}) across angles: [{angle_summary}].",
            "emp_id": req.emp_id,
            "name": req.name,
            "role": req.role,
            "workstation": req.workstation,
            "angles_enrolled": detected_angles,
            "bbox": primary_bbox or [0, 0, 100, 100]
        }
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/api/kiosk/enrolled")
def get_enrolled_faces():
    enrolled = get_enrolled_faces_dict()
    res = []
    for k, v in enrolled.items():
        res.append({
            "emp_id": v["emp_id"],
            "name": v["name"],
            "role": v["role"],
            "department": v["department"],
            "workstation": v["workstation"]
        })
    return {"enrolled": res}

class KioskProcessFrameRequest(BaseModel):
    workstation_id: str = "WS-01"
    node_id: str = "kiosk-node-01"
    image_base64: str
    camera_mode: str = "cctv"

_cctv_frame_counter = 0
_cached_cctv_poses: List[Dict] = []
_sim_stream_lock = threading.Lock()


def _draw_cctv_overlays(frame: np.ndarray, cctv_persons: List[Dict], cctv_interactions: List[Dict]) -> np.ndarray:
    """Draws live YOLOv8n + ByteTrack bounding boxes and activity labels onto a processed CCTV frame."""
    annotated = frame.copy()
    interacting_names = set()
    for inter in cctv_interactions:
        for participant in inter.get("participants", []):
            interacting_names.add(participant)
        ix, iy, iw, ih = inter["bbox"]
        cv2.rectangle(annotated, (ix, iy), (ix + iw, iy + ih), (38, 38, 220), 3)
        label = f"{inter['label']} {float(inter.get('confidence', 0.91)):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        py = max(0, iy - th - 10)
        cv2.rectangle(annotated, (ix, py), (ix + tw + 12, py + th + 10), (38, 38, 220), -1)
        cv2.putText(annotated, label, (ix + 6, py + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    for p in cctv_persons:
        state = p.get("activity_state", "Screen-facing")
        if state in ("Dialogue / Conversing", "Chit-Chat / Interaction") and p.get("name") in interacting_names:
            continue
        px, py, pw, ph = p["bbox"]
        if p.get("has_phone") or "Phone" in state:
            color = (38, 38, 220)       # Red (BGR)
        elif any(k in state for k in ("Speaking", "Dialogue", "Conversing", "Chit-Chat")):
            color = (93, 24, 190)       # Magenta/Rose (BGR)
        elif any(k in state for k in ("Away", "Idle", "Slouching")):
            color = (6, 119, 217)       # Amber (BGR)
        elif any(k in state for k in ("Reading", "Book")):
            color = (209, 132, 2)       # Blue/Cyan (BGR)
        elif "Uncertain" in state:
            color = (116, 116, 116)     # Neutral Slate Gray (BGR)
        else:
            color = (74, 163, 22)       # Green (BGR)

        cv2.rectangle(annotated, (px, py), (px + pw, py + ph), color, 2)
        label = f"{p['name']} ({state}) {float(p.get('confidence', 0.95)):.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        ly = max(0, py - th - 8)
        cv2.rectangle(annotated, (px, ly), (px + tw + 10, ly + th + 8), color, -1)
        cv2.putText(annotated, label, (px + 5, ly + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated


def _process_simulation_frame_sync(frame: np.ndarray, workstation_id: str = "WS-01", node_id: str = "sim-cctv-01"):
    """Runs real-time YOLOv8n + ByteTrack + Pose + Activity classification on a raw CCTV frame and renders overlays."""
    global _cctv_frame_counter, _cached_cctv_poses
    h, w = frame.shape[:2]
    analyzer = get_activity_analyzer()
    obj_detector = get_object_detector()

    detected_objects = obj_detector.detect(frame, conf_threshold=0.25, cctv_mode=True)
    has_person = detected_objects.get("has_person", False)

    analysis = analyzer.analyze_frame(
        [], (h, w),
        frame=frame if has_person else None,
        detected_objects=detected_objects,
        camera_mode="cctv"
    )
    activity_state = analysis.get("current_state", "Screen-facing (Working)" if has_person else "Workstation Absence (Away)")
    confidence = float(analysis.get("confidence", 0.90))

    _cctv_frame_counter += 1
    if _cctv_frame_counter % 2 == 1 or not _cached_cctv_poses:
        _cached_cctv_poses = obj_detector.detect_poses(frame, conf_threshold=0.25)

    cctv_scene = analyzer.analyze_cctv_scene(
        (h, w),
        detected_objects=detected_objects,
        identified_faces=[],
        fallback_worker=None,
        poses=_cached_cctv_poses,
        is_talking=bool(analysis.get("is_talking", False))
    )

    now_ts = time.time()
    if not is_session_paused():
        get_cctv_track_logger().log_frame(frame, cctv_scene["cctv_persons"], timestamp=now_ts)

    annotated = _draw_cctv_overlays(frame, cctv_scene["cctv_persons"], cctv_scene["cctv_interactions"])
    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    jpeg_bytes = buf.tobytes() if ok else b""

    prev_ts = last_frame_timestamps.get(workstation_id)
    last_frame_timestamps[workstation_id] = now_ts
    elapsed_sec = round(max(0.1, min(10.0, now_ts - prev_ts)), 2) if prev_ts else 0.25

    log_cctv_scene(cctv_scene["cctv_persons"], cctv_scene["cctv_interactions"], elapsed_sec)

    telemetry_packet = {
        "emp_id": "Unknown",
        "emp_name": "Crowd (CCTV Mode)" if has_person else "Workstation Empty",
        "emp_role": "Crowd Activity-Only" if has_person else "--",
        "node_id": node_id,
        "workstation_id": workstation_id,
        "activity_state": activity_state,
        "confidence": confidence,
        "duration_stats": {activity_state: elapsed_sec},
        "has_laptop": detected_objects.get("has_laptop", False),
        "camera_mode": "cctv",
        "timestamp": now_ts
    }
    return jpeg_bytes, telemetry_packet, cctv_scene, activity_state, confidence, detected_objects


@app.get("/api/simulation/stream")
async def stream_cctv_simulation(request: Request, workstation_id: str = "WS-01", node_id: str = "sim-cctv-01"):
    """Reads raw frames sequentially from simulation/classroom_cctv.mp4, runs live CV, draws overlays, and streams MJPEG."""
    video_path = os.path.abspath(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simulation", "classroom_cctv.mp4")
    )
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="simulation/classroom_cctv.mp4 not found")

    async def frame_generator():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return
        try:
            while True:
                if await request.is_disconnected():
                    break
                with _sim_stream_lock:
                    ret, frame = cap.read()
                    if not ret:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = cap.read()
                if not ret or frame is None:
                    await asyncio.sleep(0.05)
                    continue

                jpeg_bytes, telemetry_packet, cctv_scene, activity_state, confidence, detected_objects = await asyncio.to_thread(
                    _process_simulation_frame_sync, frame, workstation_id, node_id
                )

                if jpeg_bytes:
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
                    )
                    yield header + jpeg_bytes + b"\r\n"

                live_telemetry_cache[workstation_id] = {
                    "workstation_id": workstation_id,
                    "node_id": node_id,
                    "emp_id": "Unknown",
                    "emp_name": telemetry_packet["emp_name"],
                    "emp_role": telemetry_packet["emp_role"],
                    "activity_state": activity_state,
                    "confidence": round(confidence, 2),
                    "match_score": 0.0,
                    "num_faces": 0,
                    "has_laptop": detected_objects.get("has_laptop", False),
                    "has_phone": detected_objects.get("has_phone", False),
                    "camera_mode": "cctv",
                    "adaptation_info": "Crowd Activity-Only Mode",
                    "last_update": time.time(),
                    "status": "online"
                }

                log_telemetry_packet(telemetry_packet)
                mqtt_service.publish_telemetry({**telemetry_packet, "_from_server": True})

                await broadcast_ws({
                    "type": "telemetry_update",
                    "workstation": live_telemetry_cache[workstation_id],
                    "workstations": get_registered_workstations()
                })
                await broadcast_ws({
                    "type": "simulation_update",
                    "cctv_persons": cctv_scene["cctv_persons"],
                    "cctv_interactions": cctv_scene["cctv_interactions"]
                })

                await asyncio.sleep(0.03)
        finally:
            cap.release()

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


_EDGE_FRAME_LOCK = threading.Lock()
_EDGE_FRAMES: Dict[str, tuple] = {}
_EDGE_OVERLAYS: Dict[str, tuple] = {}
_EDGE_CAMERA_ENABLED = False
_EDGE_INFER_URL = os.getenv("EDGE_INFERENCE_URL", "http://192.168.137.200:8082")
_EDGE_WEBRTC_URL = os.getenv("EDGE_WEBRTC_URL", "").strip()
_LAST_RUNTIME_BANNER: Optional[str] = None


def _get_edge_webrtc_url() -> str:
    """Returns the MediaMTX WebRTC base URL (http://<pi-ip>:8889) for the active Raspberry Pi."""
    if _EDGE_WEBRTC_URL:
        return _EDGE_WEBRTC_URL.rstrip("/")
    from urllib.parse import urlparse
    with _EDGE_FRAME_LOCK:
        infer_url = _EDGE_INFER_URL
    parsed = urlparse(infer_url)
    host = parsed.hostname or "192.168.137.200"
    return f"http://{host}:8889"


def _log_runtime_location(models_location: str):
    """Prints a single-line status banner when the active AI model host changes."""
    global _LAST_RUNTIME_BANNER
    if _LAST_RUNTIME_BANNER == models_location:
        return
    _LAST_RUNTIME_BANNER = models_location
    print(f"[SMARTWORK] Frontend: Laptop | AI Models: {models_location}")


def _offload_cctv_to_pi(raw_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Forwards a CCTV JPEG frame to the Raspberry Pi (:8082) over HTTP and receives the response via MQTT."""
    request_id = ""
    try:
        import requests as _req
        with _EDGE_FRAME_LOCK:
            url = _EDGE_INFER_URL
        headers = {"Content-Type": "image/jpeg"}
        use_mqtt = bool(mqtt_service.is_connected)
        if use_mqtt:
            request_id = uuid.uuid4().hex
            mqtt_service.create_cctv_waiter(request_id)
            headers["X-Request-Id"] = request_id
        resp = _req.post(
            f"{url.rstrip('/')}/infer/cctv-frame",
            data=raw_bytes,
            headers=headers,
            timeout=6.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("via") == "mqtt" and request_id:
                mqtt_data = mqtt_service.wait_cctv_response(request_id, timeout=6.0)
                if mqtt_data and mqtt_data.get("success"):
                    mqtt_data.setdefault("via", "mqtt")
                    return mqtt_data
                return None
            if data.get("success") and "cctv_scene" in data:
                return data
    except Exception:
        pass
    finally:
        if request_id:
            mqtt_service.clear_cctv_waiter(request_id)
    return None


class EdgeControlRequest(BaseModel):
    active: bool


@app.post("/api/edge/control")
async def control_edge_camera(req: EdgeControlRequest):
    """Boss Control: enables or disables the Raspberry Pi edge camera."""
    global _EDGE_CAMERA_ENABLED
    with _EDGE_FRAME_LOCK:
        _EDGE_CAMERA_ENABLED = bool(req.active)
        if not _EDGE_CAMERA_ENABLED:
            _EDGE_FRAMES.clear()
            _EDGE_OVERLAYS.clear()
    if not _EDGE_CAMERA_ENABLED:
        await broadcast_ws({"type": "edge_overlay_clear"})
    return {"success": True, "enabled": _EDGE_CAMERA_ENABLED}


async def _apply_edge_overlay(payload: dict, source_ip: str = "unknown", transport: str = "HTTP") -> bool:
    """Stores an incoming edge AI overlay (from MQTT or HTTP) and broadcasts it to WebSockets."""
    global _EDGE_INFER_URL
    node_id = str(payload.get("node_id") or "pi-node-01")
    infer_port = int(payload.get("infer_port") or 8082)
    with _EDGE_FRAME_LOCK:
        if source_ip not in ("unknown", "127.0.0.1", "::1", ""):
            _EDGE_INFER_URL = f"http://{source_ip}:{infer_port}"
        if not _EDGE_CAMERA_ENABLED:
            return False
        _EDGE_OVERLAYS[node_id] = (payload, time.time())

    stream_mode = payload.get("stream_mode", "webrtc")
    label = "WebRTC + RTSP AI" if stream_mode == "webrtc" else "MJPEG"
    host_info = f" @ {source_ip}" if source_ip not in ("unknown", "") else ""
    _log_runtime_location(f"Raspberry Pi ({node_id}{host_info} | {label} | {transport})")
    await broadcast_ws({"type": "edge_overlay", "overlay": payload})
    return True


@app.post("/api/edge/overlay")
async def ingest_edge_overlay(request: Request):
    """HTTP fallback endpoint for lightweight AI bounding-box/name metadata from the Pi."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"success": False, "error": "Invalid JSON"}, status_code=400)

    client_ip = request.client.host if request.client else "unknown"
    enabled = await _apply_edge_overlay(payload, source_ip=client_ip, transport="HTTP")
    if not enabled:
        return {"success": False, "enabled": False}
    return {"success": True}


@app.post("/api/edge/whep")
async def proxy_edge_whep(request: Request, path: str = "cam"):
    """Proxies WebRTC WHEP SDP negotiation from browser to the Raspberry Pi MediaMTX server (:8889)."""
    import requests as _req
    sdp_offer = await request.body()
    if not sdp_offer:
        raise HTTPException(status_code=400, detail="Missing SDP offer")
    target = f"{_get_edge_webrtc_url()}/{path.strip('/')}/whep"
    try:
        resp = await asyncio.to_thread(
            _req.post,
            target,
            data=sdp_offer,
            headers={"Content-Type": "application/sdp"},
            timeout=5.0,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Pi WebRTC stream unreachable ({target}): {exc}")
    headers = {}
    if resp.headers.get("Location"):
        headers["Location"] = resp.headers["Location"]
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("Content-Type", "application/sdp"),
        headers=headers,
    )


@app.post("/api/edge/frame")
async def ingest_edge_frame(request: Request, node_id: str = "pi-node-01"):
    """Receives an annotated JPEG frame from a remote Raspberry Pi edge node."""
    global _EDGE_INFER_URL
    raw = await request.body()
    if not raw:
        return {"success": False, "error": "Empty frame"}
    with _EDGE_FRAME_LOCK:
        client_ip = request.client.host if request.client else "unknown"
        if client_ip not in ("unknown", "127.0.0.1", "::1"):
            _EDGE_INFER_URL = f"http://{client_ip}:8082"
        if not _EDGE_CAMERA_ENABLED:
            return {"success": False, "enabled": False}
        _EDGE_FRAMES[node_id] = (raw, time.time())
    _log_runtime_location(f"Raspberry Pi ({node_id} @ {client_ip})")
    return {"success": True}


@app.get("/api/edge/status")
def get_edge_stream_status(node_id: Optional[str] = None):
    """Returns whether Boss Control enabled the Pi camera and whether WebRTC/MJPEG is active."""
    now = time.time()
    with _EDGE_FRAME_LOCK:
        enabled = _EDGE_CAMERA_ENABLED
        if not enabled:
            return {
                "enabled": False,
                "active": False,
                "node_id": None,
                "age_sec": None,
                "stream_mode": None,
                "stream_url": None,
                "webrtc_url": None,
            }
        if node_id and node_id in _EDGE_OVERLAYS:
            ov, ts = _EDGE_OVERLAYS[node_id]
            age = round(now - ts, 2)
            return {
                "enabled": True,
                "active": age <= 8.0,
                "node_id": node_id,
                "age_sec": age,
                "stream_mode": ov.get("stream_mode", "webrtc"),
                "stream_url": "/api/edge/video_feed",
                "webrtc_url": "/api/edge/whep",
            }
        if _EDGE_OVERLAYS:
            latest_id, (ov, ts) = max(_EDGE_OVERLAYS.items(), key=lambda kv: kv[1][1])
            age = round(now - ts, 2)
            return {
                "enabled": True,
                "active": age <= 8.0,
                "node_id": latest_id,
                "age_sec": age,
                "stream_mode": ov.get("stream_mode", "webrtc"),
                "stream_url": "/api/edge/video_feed",
                "webrtc_url": "/api/edge/whep",
            }
        if node_id and node_id in _EDGE_FRAMES:
            _, ts = _EDGE_FRAMES[node_id]
            age = round(now - ts, 2)
            return {
                "enabled": True,
                "active": age <= 8.0,
                "node_id": node_id,
                "age_sec": age,
                "stream_mode": "mjpeg",
                "stream_url": "/api/edge/video_feed",
                "webrtc_url": "/api/edge/whep",
            }
        if _EDGE_FRAMES:
            latest_id, (_, ts) = max(_EDGE_FRAMES.items(), key=lambda kv: kv[1][1])
            age = round(now - ts, 2)
            return {
                "enabled": True,
                "active": age <= 8.0,
                "node_id": latest_id,
                "age_sec": age,
                "stream_mode": "mjpeg",
                "stream_url": "/api/edge/video_feed",
                "webrtc_url": "/api/edge/whep",
            }
    return {
        "enabled": True,
        "active": False,
        "node_id": None,
        "age_sec": None,
        "stream_mode": None,
        "stream_url": "/api/edge/video_feed",
        "webrtc_url": "/api/edge/whep",
    }


@app.get("/api/edge/video_feed")
async def edge_video_feed(request: Request, node_id: Optional[str] = None):
    """MJPEG stream of the latest annotated frames pushed by the Raspberry Pi edge node."""
    async def frame_generator():
        last_sent_ts = 0.0
        while True:
            if await request.is_disconnected():
                break
            jpeg_bytes = None
            frame_ts = 0.0
            with _EDGE_FRAME_LOCK:
                if node_id and node_id in _EDGE_FRAMES:
                    jpeg_bytes, frame_ts = _EDGE_FRAMES[node_id]
                elif _EDGE_FRAMES:
                    _, (jpeg_bytes, frame_ts) = max(_EDGE_FRAMES.items(), key=lambda kv: kv[1][1])

            if jpeg_bytes is not None and frame_ts > last_sent_ts:
                last_sent_ts = frame_ts
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
                await asyncio.sleep(0.01)
            else:
                await asyncio.sleep(0.03)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.post("/api/cctv/reset-tracker")
async def reset_cctv_tracker():
    """Resets ByteTrack & CCTV interaction pair memory on video restart/switch."""
    global _cctv_frame_counter, _cached_cctv_poses
    _cctv_frame_counter = 0
    _cached_cctv_poses = []
    try:
        get_object_detector().reset_tracker()
        get_activity_analyzer().reset_cctv_state()
    except Exception:
        pass
    try:
        import requests as _req
        with _EDGE_FRAME_LOCK:
            url = _EDGE_INFER_URL
        await asyncio.to_thread(_req.post, f"{url.rstrip('/')}/infer/reset-cctv", timeout=2.0)
    except Exception:
        pass
    return {"success": True}


@app.post("/api/kiosk/process-frame")
async def kiosk_process_frame(req: KioskProcessFrameRequest, request: Request):
    global _cctv_frame_counter, _cached_cctv_poses
    try:
        img_data = req.image_base64
        if "," in img_data:
            img_data = img_data.split(",")[1]
        raw_bytes = base64.b64decode(img_data)
        nparr = np.frombuffer(raw_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return {"error": "Invalid frame"}

        h, w = frame.shape[:2]
        is_cctv_mode = (req.camera_mode == "cctv")

        # In CCTV simulation mode, offload AI inference to the Raspberry Pi (:8082) when reachable
        pi_cctv = await asyncio.to_thread(_offload_cctv_to_pi, raw_bytes) if is_cctv_mode else None
        if pi_cctv is not None:
            via_label = " | Response: MQTT" if pi_cctv.get("via") == "mqtt" else ""
            _log_runtime_location(f"Raspberry Pi ({_EDGE_INFER_URL}{via_label})")
            detected_objects = pi_cctv.get("detected_objects") or {}
            cctv_scene = pi_cctv.get("cctv_scene") or {"cctv_persons": [], "cctv_interactions": []}
            now_ts = time.time()
            prev_ts = last_frame_timestamps.get(req.workstation_id)
            last_frame_timestamps[req.workstation_id] = now_ts
            elapsed_sec = round(max(0.1, min(10.0, now_ts - prev_ts)), 2) if prev_ts else 0.8
            log_cctv_scene(cctv_scene["cctv_persons"], cctv_scene["cctv_interactions"], elapsed_sec)
            alert_triggered = None
            if not is_session_paused():
                get_cctv_track_logger().log_frame(frame, cctv_scene["cctv_persons"], timestamp=now_ts)
                admin_cookie_email = (request.cookies.get("smartwork_admin_email") or "").strip()
                alert_triggered = _maybe_trigger_cctv_live_alerts(frame, cctv_scene, fallback_email=admin_cookie_email)
            return {
                "success": True,
                "emp_id": "Unknown",
                "name": "CCTV Scene (Pi Edge)",
                "role": "CCTV Crowd",
                "activity_state": "CCTV Monitoring",
                "confidence": 0.95,
                "num_faces": 0,
                "faces_bbox": [],
                "person_boxes": detected_objects.get("person_boxes", []),
                "has_person": detected_objects.get("has_person", False),
                "is_profile_view": False,
                "objects": detected_objects.get("objects", []),
                "has_phone": detected_objects.get("has_phone", False),
                "has_laptop": detected_objects.get("has_laptop", False),
                "camera_mode": "cctv",
                "adaptation_info": "Pi Edge Inference (:8082)",
                "identified_faces": [],
                "cctv_persons": cctv_scene["cctv_persons"],
                "cctv_interactions": cctv_scene["cctv_interactions"],
                "total_people": len(cctv_scene["cctv_persons"]),
                "confident_people": sum(1 for p in cctv_scene["cctv_persons"] if p.get("is_confident", True)),
                "alert_triggered": alert_triggered,
                "is_smiling": False,
                "smile_ratio": 0.0,
                "is_talking": False,
                "talking_score": 0.0,
                "primary_talking": False,
                "colleague_talking": False,
                "mouth_movement": 0.0,
            }

        _log_runtime_location("Laptop (Local Fallback)")
        analyzer = get_activity_analyzer()
        obj_detector = get_object_detector()

        engine = None if is_cctv_mode else get_face_engine()
        faces = [] if is_cctv_mode else engine.detect_faces(frame)
        detected_objects = obj_detector.detect(frame, conf_threshold=0.25, cctv_mode=is_cctv_mode)

        if faces and not is_cctv_mode:
            phone_boxes = detected_objects.get("phone_boxes", [])
            faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
            primary_area = max(1, faces[0]["bbox"][2] * faces[0]["bbox"][3])
            filtered_faces = []
            for idx, f in enumerate(faces):
                fx, fy, fw, fh = f["bbox"]
                fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
                # Ignore false-positive faces on phone cases/screens (stickers, wallpapers, etc.)
                in_phone = any(
                    px <= fcx <= px + pw and py <= fcy <= py + ph
                    for px, py, pw, ph in phone_boxes
                )
                if in_phone and (idx > 0 or (fw * fh) < primary_area * 0.5):
                    continue
                # Ignore tiny or low-confidence secondary detections (stickers, posters, patterns)
                if idx > 0:
                    f_area = fw * fh
                    if fw < 45 or fh < 45 or f_area < primary_area * 0.15 or f.get("score", 0.0) < 0.72:
                        continue
                filtered_faces.append(f)
            faces = filtered_faces

        identified_faces = []
        if is_cctv_mode:
            # Large Crowd / CCTV Mode: anonymous YOLOv8n + ByteTrack activity-only (no SFace name matching)
            analyzer.track_identity_memory.clear()
            matched_id = "Unknown"
            match_score = 0.0
            emp_name = "Crowd (CCTV Mode)" if detected_objects.get("has_person", False) else "Workstation Empty"
            emp_role = "Crowd Activity-Only" if detected_objects.get("has_person", False) else "--"
            analysis = analyzer.analyze_frame(
                [], (h, w),
                frame=frame if detected_objects.get("has_person", False) else None,
                detected_objects=detected_objects,
                camera_mode="cctv"
            )
            activity_state = analysis.get(
                "current_state",
                "Screen-facing (Working)" if detected_objects.get("has_person", False) else "Workstation Absence (Away)"
            )
            confidence = float(analysis.get("confidence", 0.90))
        elif faces and len(faces) > 0:
            faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
            enrolled = get_enrolled_faces_dict()

            # Multi-person SFace feature extraction & matching for ALL detected faces.
            # To prevent crowd lag in classrooms, reuse ByteTrack identity memory for already-identified
            # tracks between periodic refresh frames (every 15 frames).
            person_tracks = detected_objects.get("person_tracks", [])
            is_refresh_frame = (_cctv_frame_counter % 15 == 0)

            for idx, f in enumerate(faces):
                fx, fy, fw, fh = f["bbox"]
                fcx, fcy = fx + fw / 2.0, fy + fh / 2.0

                cached_identity = None
                if not is_refresh_frame and person_tracks:
                    for tr in person_tracks:
                        tid = tr.get("track_id")
                        if tid is None or tid not in analyzer.track_identity_memory:
                            continue
                        px, py, pw, ph = tr["box"]
                        if (px - pw * 0.15 <= fcx <= px + pw * 1.15) and (py - ph * 0.15 <= fcy <= py + ph * 0.75):
                            cached_identity = analyzer.track_identity_memory[tid]
                            break

                if cached_identity:
                    fid = cached_identity["emp_id"]
                    fscore = 0.95
                    fname = cached_identity["name"]
                    frole = cached_identity["role"]
                else:
                    feat = engine.extract_feature(frame, f["raw_face"])
                    fid, fscore = engine.identify_face(feat)
                    finfo = enrolled.get(fid, {})
                    if fid != "Unknown" and finfo:
                        fname = finfo.get("name", fid)
                        frole = finfo.get("role", "Team Member")
                    else:
                        fname = "Active Worker (Unregistered)" if idx == 0 else "Colleague"
                        frole = "Face Not Enrolled" if idx == 0 else "Visitor"

                identified_faces.append({
                    "emp_id": fid,
                    "name": fname,
                    "role": frole,
                    "score": round(float(fscore), 2),
                    "bbox": f["bbox"]
                })

            primary_info = identified_faces[0]
            matched_id = primary_info["emp_id"]
            match_score = primary_info["score"]
            emp_name = primary_info["name"]
            emp_role = primary_info["role"]

            # Save to persistent worker memory for this workstation
            if matched_id != "Unknown":
                workstation_active_worker[req.workstation_id] = {
                    "emp_id": matched_id,
                    "name": emp_name,
                    "role": emp_role,
                    "time": time.time()
                }

            # Activity analysis adaptable for both webcams and CCTV cameras
            analysis = analyzer.analyze_frame(
                faces, (h, w),
                frame=frame,
                detected_objects=detected_objects,
                camera_mode=req.camera_mode
            )
            activity_state = analysis.get("current_state", "Screen-facing (Working)")
            confidence = float(analysis.get("confidence", 0.95))
        elif detected_objects.get("has_person", False):
            # Omnidirectional / All-Angle View:
            # Person is at the desk (seen from side profile, 3/4 turn, or back of head)
            cached_worker = workstation_active_worker.get(req.workstation_id)
            if cached_worker and (time.time() - cached_worker.get("time", 0)) < 600.0 and cached_worker.get("emp_id") != "Unknown":
                matched_id = cached_worker["emp_id"]
                match_score = 0.92
                emp_name = cached_worker["name"]
                emp_role = cached_worker["role"]
            else:
                # Look up enrolled worker by workstation assignment (e.g. WS-01)
                enrolled = get_enrolled_faces_dict()
                assigned_emp = next((v for v in enrolled.values() if v.get("workstation") == req.workstation_id), None)
                if assigned_emp:
                    matched_id = assigned_emp["emp_id"]
                    match_score = 0.88
                    emp_name = assigned_emp["name"]
                    emp_role = assigned_emp.get("role", "Team Member")
                else:
                    matched_id = "Unknown"
                    match_score = 0.0
                    emp_name = "Active Worker (Side/Profile View)"
                    emp_role = "Workstation Engaged"

            analysis = analyzer.analyze_frame(
                [], (h, w),
                frame=frame,
                detected_objects=detected_objects,
                camera_mode=req.camera_mode
            )
            activity_state = analysis.get("current_state", "Screen-facing (Working)")
            confidence = float(analysis.get("confidence", 0.90))
        else:
            # Absence: Neither face nor person body detected anywhere in frame
            analysis = analyzer.analyze_frame(
                [], (h, w),
                detected_objects=detected_objects,
                camera_mode=req.camera_mode
            )
            activity_state = analysis.get("current_state", "Workstation Absence (Away)")
            confidence = float(analysis.get("confidence", 0.95))
            matched_id = "Unknown"
            match_score = 0.0
            emp_name = "Workstation Empty"
            emp_role = "--"

        # Update cache & log telemetry
        live_telemetry_cache[req.workstation_id] = {
            "workstation_id": req.workstation_id,
            "node_id": req.node_id,
            "emp_id": matched_id,
            "emp_name": emp_name,
            "emp_role": emp_role,
            "activity_state": activity_state,
            "confidence": round(confidence, 2),
            "match_score": round(match_score, 2),
            "num_faces": len(faces) if faces else 0,
            "has_laptop": detected_objects.get("has_laptop", False),
            "has_phone": detected_objects.get("has_phone", False),
            "camera_mode": analysis.get("camera_mode", "webcam"),
            "adaptation_info": analysis.get("adaptation_info", ""),
            "last_update": time.time(),
            "status": "online"
        }

        # Periodic visible-screen crop while Screen-facing (ephemeral in-memory only)
        if "Screen-facing" in activity_state and detected_objects.get("laptop_boxes"):
            maybe_store_screen_snapshot(frame, detected_objects["laptop_boxes"], emp_name)

        # Compute actual elapsed wall-clock seconds since the previous frame for this workstation
        now_ts = time.time()
        prev_ts = last_frame_timestamps.get(req.workstation_id)
        last_frame_timestamps[req.workstation_id] = now_ts
        elapsed_sec = round(max(0.1, min(10.0, now_ts - prev_ts)), 2) if prev_ts else 0.8

        # Log into ephemeral session telemetry
        telemetry_packet = {
            "emp_id": matched_id if matched_id != "Unknown" else (emp_name if emp_name != "Workstation Empty" else "Unknown"),
            "emp_name": emp_name,
            "emp_role": emp_role,
            "node_id": req.node_id,
            "workstation_id": req.workstation_id,
            "activity_state": activity_state,
            "confidence": confidence,
            "duration_stats": {activity_state: elapsed_sec},
            "has_laptop": detected_objects.get("has_laptop", False),
            "camera_mode": analysis.get("camera_mode", "webcam"),
            "timestamp": now_ts
        }
        log_telemetry_packet(telemetry_packet)

        # Publish to MQTT Broker
        mqtt_service.publish_telemetry({**telemetry_packet, "_from_server": True})

        # Broadcast via WebSocket to Laptop View (Dashboard)
        await broadcast_ws({
            "type": "telemetry_update",
            "workstation": live_telemetry_cache[req.workstation_id],
            "workstations": get_registered_workstations()
        })

        if not is_cctv_mode and not is_session_paused():
            _maybe_trigger_workstation_live_alerts(
                workstation_id=req.workstation_id,
                emp_id=matched_id,
                emp_name=emp_name,
                activity_state=activity_state,
                confidence=confidence,
                node_id=req.node_id,
                has_phone=bool(detected_objects.get("has_phone", False)),
                frame=frame,
                fallback_email=(request.cookies.get("smartwork_admin_email") or "").strip(),
            )

        # Multi-person CCTV scene breakdown (ByteTrack IDs + YOLOv8-Pose + Interaction clusters)
        cctv_scene = {"cctv_persons": [], "cctv_interactions": []}
        alert_triggered = None
        if analysis.get("camera_mode") == "cctv" or req.camera_mode == "cctv":
            _cctv_frame_counter += 1
            if _cctv_frame_counter % 2 == 1 or not _cached_cctv_poses:
                _cached_cctv_poses = obj_detector.detect_poses(frame, conf_threshold=0.25)
            cctv_scene = analyzer.analyze_cctv_scene(
                (h, w),
                detected_objects=detected_objects,
                identified_faces=[] if is_cctv_mode else identified_faces,
                fallback_worker=None if is_cctv_mode else {"emp_id": matched_id, "name": emp_name, "role": emp_role},
                poses=_cached_cctv_poses,
                is_talking=bool(analysis.get("is_talking", False))
            )
            log_cctv_scene(cctv_scene["cctv_persons"], cctv_scene["cctv_interactions"], elapsed_sec)
            if not is_session_paused():
                get_cctv_track_logger().log_frame(frame, cctv_scene["cctv_persons"], timestamp=now_ts)
                admin_cookie_email = (request.cookies.get("smartwork_admin_email") or "").strip()
                alert_triggered = _maybe_trigger_cctv_live_alerts(frame, cctv_scene, fallback_email=admin_cookie_email)

        return {
            "success": True,
            "emp_id": matched_id,
            "name": emp_name,
            "role": emp_role,
            "activity_state": activity_state,
            "confidence": round(confidence, 2),
            "num_faces": len(faces) if faces else 0,
            "faces_bbox": [f["bbox"] for f in faces] if faces else [],
            "person_boxes": detected_objects.get("person_boxes", []),
            "has_person": detected_objects.get("has_person", False),
            "is_profile_view": analysis.get("is_profile_view", False),
            "objects": detected_objects.get("objects", []),
            "has_phone": detected_objects.get("has_phone", False),
            "has_laptop": detected_objects.get("has_laptop", False),
            "camera_mode": analysis.get("camera_mode", "webcam"),
            "adaptation_info": analysis.get("adaptation_info", ""),
            "identified_faces": identified_faces,
            "cctv_persons": cctv_scene["cctv_persons"],
            "cctv_interactions": cctv_scene["cctv_interactions"],
            "total_people": len(cctv_scene["cctv_persons"]),
            "confident_people": sum(1 for p in cctv_scene["cctv_persons"] if p.get("is_confident", True)),
            "alert_triggered": alert_triggered,
            "is_smiling": analysis.get("is_smiling", False),
            "smile_ratio": analysis.get("smile_ratio", 0.0),
            "is_talking": analysis.get("is_talking", False),
            "talking_score": analysis.get("talking_score", 0.0),
            "primary_talking": analysis.get("primary_talking", False),
            "colleague_talking": analysis.get("colleague_talking", False),
            "mouth_movement": analysis.get("mouth_movement", 0.0)
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

# --- CCTV Live Alert Configuration & Triggering ---
_CCTV_ALERT_LOCK = threading.Lock()
_CCTV_ALERT_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "events": ["Phone Usage"],
    "cooldown_sec": 15,
    "recipient_email": "",
}
_CCTV_ALERT_LAST_SENT: Dict[str, float] = {}


class CctvAlertConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    events: Optional[List[str]] = None
    cooldown_sec: Optional[int] = None
    recipient_email: Optional[str] = None


@app.get("/api/cctv/alerts/config")
def get_cctv_alert_config(request: Request):
    with _CCTV_ALERT_LOCK:
        cfg = dict(_CCTV_ALERT_CONFIG)
    if not cfg.get("recipient_email"):
        cfg["recipient_email"] = (request.cookies.get("smartwork_admin_email") or "").strip()
    return {"success": True, "config": cfg}


@app.post("/api/cctv/alerts/config")
def update_cctv_alert_config(req: CctvAlertConfigRequest, request: Request):
    allowed_events = {"Phone Usage", "Dialogue / Conversing", "Looking Away / Idle", "Workstation Absence"}
    with _CCTV_ALERT_LOCK:
        if req.enabled is not None:
            _CCTV_ALERT_CONFIG["enabled"] = bool(req.enabled)
        if req.events is not None:
            _CCTV_ALERT_CONFIG["events"] = [e for e in req.events if e in allowed_events]
        if req.cooldown_sec is not None:
            _CCTV_ALERT_CONFIG["cooldown_sec"] = max(10, min(600, int(req.cooldown_sec)))
        if req.recipient_email is not None:
            _CCTV_ALERT_CONFIG["recipient_email"] = req.recipient_email.strip()
        elif not _CCTV_ALERT_CONFIG.get("recipient_email"):
            _CCTV_ALERT_CONFIG["recipient_email"] = (request.cookies.get("smartwork_admin_email") or "").strip()
        cfg = dict(_CCTV_ALERT_CONFIG)
    return {"success": True, "config": cfg}


_WS_ALERT_LAST_SENT: Dict[str, float] = {}


def _maybe_trigger_workstation_live_alerts(
    workstation_id: str,
    emp_id: str,
    emp_name: str,
    activity_state: str,
    confidence: float,
    node_id: str = "pi-node-01",
    has_phone: bool = False,
    frame: Optional[np.ndarray] = None,
    fallback_email: str = "",
) -> Optional[str]:
    """Checks enabled live alert events for Workstation Mode and sends an email notification."""
    if is_session_paused():
        return None
    with _CCTV_ALERT_LOCK:
        if not _CCTV_ALERT_CONFIG.get("enabled"):
            return None
        enabled_events = list(_CCTV_ALERT_CONFIG.get("events") or [])
        cooldown_sec = int(_CCTV_ALERT_CONFIG.get("cooldown_sec", 15))
        recipient = (
            _CCTV_ALERT_CONFIG.get("recipient_email")
            or fallback_email
            or os.getenv("ADMIN_EMAIL", "")
        ).strip()

    if not enabled_events or not recipient:
        return None

    state_str = activity_state or ""
    who = f"{emp_name} ({emp_id})" if emp_id and emp_id != "Unknown" and emp_name != emp_id else (emp_name or "Unregistered Worker")
    conf_pct = f"{round(float(confidence) * 100)}%"

    matched_event: Optional[tuple] = None
    if "Phone Usage" in enabled_events and (has_phone or "Phone" in state_str or "Doomscrolling" in state_str):
        matched_event = (
            "Phone Usage",
            f"{who} at Workstation {workstation_id} was flagged for Phone Usage (confidence {conf_pct}).",
        )
    elif "Dialogue / Conversing" in enabled_events and (
        "Dialogue" in state_str or "Conversing" in state_str or "Chit-Chat" in state_str or "Interaction" in state_str
    ):
        matched_event = (
            "Dialogue / Conversing",
            f"{who} at Workstation {workstation_id} was flagged for Dialogue / Conversing (confidence {conf_pct}).",
        )
    elif "Looking Away / Idle" in enabled_events and (
        "Looking Away" in state_str or "Not Engaged" in state_str or "Idle" in state_str or "Slouching" in state_str or "Smiling" in state_str
    ):
        matched_event = (
            "Looking Away / Idle",
            f"{who} at Workstation {workstation_id} was flagged for Looking Away / Idle (confidence {conf_pct}).",
        )
    elif "Workstation Absence" in enabled_events and ("Absence" in state_str or "Away" in state_str):
        matched_event = (
            "Workstation Absence",
            f"Workstation {workstation_id} is currently unattended / Away (confidence {conf_pct}).",
        )

    if not matched_event:
        return None

    ev_name, ev_details = matched_event
    now_ts = time.time()
    cooldown_key = f"{workstation_id}:{ev_name}"
    with _CCTV_ALERT_LOCK:
        last_ts = _WS_ALERT_LAST_SENT.get(cooldown_key, 0.0)
        if (now_ts - last_ts) < cooldown_sec:
            return None
        _WS_ALERT_LAST_SENT[cooldown_key] = now_ts

    jpeg_bytes: Optional[bytes] = None
    has_webrtc_stream = False
    if frame is not None:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            jpeg_bytes = buf.tobytes()
    else:
        with _EDGE_FRAME_LOCK:
            cached = _EDGE_FRAMES.get(node_id) or (max(_EDGE_FRAMES.values(), key=lambda x: x[1]) if _EDGE_FRAMES else None)
            if cached and (now_ts - cached[1]) <= 10.0:
                jpeg_bytes = cached[0]
            ov_entry = _EDGE_OVERLAYS.get(node_id)
            if ov_entry and (now_ts - ov_entry[1]) <= 10.0 and ov_entry[0].get("stream_mode") == "webrtc":
                has_webrtc_stream = True

    def _send_bg():
        snap_bytes = jpeg_bytes
        if snap_bytes is None and has_webrtc_stream:
            # Grab an instant in-memory snapshot from the Pi (:8082/infer/snapshot),
            # falling back to MediaMTX RTSP only if unavailable.
            try:
                import requests as _req
                from urllib.parse import urlparse
                with _EDGE_FRAME_LOCK:
                    infer_url = _EDGE_INFER_URL
                if infer_url:
                    snap_resp = _req.get(f"{infer_url.rstrip('/')}/infer/snapshot", timeout=1.0)
                    if snap_resp.status_code == 200 and snap_resp.content:
                        snap_bytes = snap_resp.content
                if snap_bytes is None and infer_url:
                    host = urlparse(infer_url).hostname
                    if host:
                        rtsp_cap = cv2.VideoCapture(f"rtsp://{host}:8554/cam", cv2.CAP_FFMPEG)
                        if rtsp_cap.isOpened():
                            ok_r, fr_r = rtsp_cap.read()
                            rtsp_cap.release()
                            if ok_r and fr_r is not None:
                                ok_e, buf_e = cv2.imencode(".jpg", fr_r, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                                if ok_e:
                                    snap_bytes = buf_e.tobytes()
                        else:
                            rtsp_cap.release()
            except Exception:
                pass

        res = send_cctv_alert_email(
            event_type=ev_name,
            details=ev_details,
            jpeg_bytes=snap_bytes,
            recipient_email=recipient,
            mode_title="Live Workstation Alert",
        )
        if res.get("sent"):
            print(f"[WORKSTATION ALERT] Sent {ev_name} alert to {recipient}")
        else:
            print(f"[WORKSTATION ALERT] Failed to send {ev_name} alert: {res.get('error')}")

    threading.Thread(target=_send_bg, daemon=True).start()
    return ev_name


def _maybe_trigger_cctv_live_alerts(
    frame: np.ndarray,
    cctv_scene: Dict[str, Any],
    fallback_email: str = "",
) -> Optional[str]:
    """Checks enabled CCTV live alert events and dispatches an annotated snapshot email in the background."""
    with _CCTV_ALERT_LOCK:
        if not _CCTV_ALERT_CONFIG.get("enabled"):
            return None
        enabled_events = list(_CCTV_ALERT_CONFIG.get("events") or [])
        cooldown_sec = int(_CCTV_ALERT_CONFIG.get("cooldown_sec", 15))
        recipient = (_CCTV_ALERT_CONFIG.get("recipient_email") or fallback_email or "").strip()

    if not enabled_events or not recipient:
        return None

    persons = cctv_scene.get("cctv_persons") or []
    interactions = cctv_scene.get("cctv_interactions") or []
    if not persons:
        return None

    matched_events: List[tuple] = []
    if "Phone Usage" in enabled_events:
        phone_people = [p for p in persons if p.get("has_phone") or "Phone" in (p.get("activity_state") or "")]
        if phone_people:
            matched_events.append((
                "Phone Usage",
                f"{len(phone_people)} person(s) flagged for Phone Usage out of {len(persons)} tracked."
            ))
    if "Dialogue / Conversing" in enabled_events:
        conv_people = [p for p in persons if "Dialogue" in (p.get("activity_state") or "") or "Conversing" in (p.get("activity_state") or "")]
        if interactions or conv_people:
            matched_events.append((
                "Dialogue / Conversing",
                f"{max(len(interactions), len(conv_people) // 2)} interaction(s) detected among {len(persons)} tracked."
            ))
    if "Looking Away / Idle" in enabled_events:
        idle_people = [p for p in persons if "Looking Away" in (p.get("activity_state") or "") or "Slouching" in (p.get("activity_state") or "")]
        if idle_people:
            matched_events.append((
                "Looking Away / Idle",
                f"{len(idle_people)} person(s) Looking Away / Slouching out of {len(persons)} tracked."
            ))

    if not matched_events:
        return None

    now_ts = time.time()
    to_send: Optional[tuple] = None
    with _CCTV_ALERT_LOCK:
        for ev_name, ev_details in matched_events:
            last_ts = _CCTV_ALERT_LAST_SENT.get(ev_name, 0.0)
            if (now_ts - last_ts) >= cooldown_sec:
                _CCTV_ALERT_LAST_SENT[ev_name] = now_ts
                to_send = (ev_name, ev_details)
                break

    if not to_send:
        return None

    ev_name, ev_details = to_send
    annotated = _draw_cctv_overlays(frame.copy(), persons, interactions)
    ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    jpeg_bytes = buf.tobytes() if ok else None

    def _send_bg():
        res = send_cctv_alert_email(
            event_type=ev_name,
            details=ev_details,
            jpeg_bytes=jpeg_bytes,
            recipient_email=recipient,
        )
        if not res.get("sent"):
            print(f"[CCTV ALERT] Failed to send {ev_name} alert: {res.get('error')}")

    threading.Thread(target=_send_bg, daemon=True).start()
    return ev_name


def _scan_video_total_people(video_path: str, sample_frames: int = 25) -> int:
    """Scans evenly spaced frames across a video once and returns a robust 95th-percentile person count."""
    obj_detector = get_object_detector()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        counts = []
        if total_frames <= 0:
            for _ in range(sample_frames):
                ret, frame = cap.read()
                if not ret:
                    break
                counts.append(obj_detector.count_persons_static(frame, cctv_mode=True))
        else:
            step = max(1, total_frames // sample_frames)
            for s in range(sample_frames):
                idx = min(total_frames - 1, s * step)
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    continue
                counts.append(obj_detector.count_persons_static(frame, cctv_mode=True))

        if not counts:
            return 0
        counts.sort()
        pct_idx = min(len(counts) - 1, int(round(0.95 * (len(counts) - 1))))
        return counts[pct_idx]
    finally:
        cap.release()


@app.post("/api/cctv/scan-total-people")
async def scan_cctv_total_people(
    video_name: Optional[str] = Form(default=None),
    file: Optional[UploadFile] = File(default=None),
):
    """One-time full-footage scan to lock Total People for the selected or uploaded CCTV video."""
    import tempfile
    temp_path = None
    try:
        if file is not None:
            suffix = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                temp_path = tmp.name
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    tmp.write(chunk)
            target_path = temp_path
        elif video_name:
            safe_name = os.path.basename(video_name)
            target_path = os.path.join(os.path.dirname(base_dir), "simulation", safe_name)
            if not os.path.exists(target_path):
                return {"success": False, "total_people": 0, "error": "Video not found"}
        else:
            return {"success": False, "total_people": 0, "error": "No video provided"}

        total_people = await asyncio.to_thread(_scan_video_total_people, target_path, 25)
        return {"success": True, "total_people": total_people}
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


# --- Telemetry & Dashboard Stats ---
class TelemetryPayload(BaseModel):
    node_id: str
    workstation_id: str
    emp_id: str
    activity_state: str
    confidence: float
    duration_stats: Dict[str, float]
    percentages: Dict[str, float]
    total_tracked_seconds: float
    head_pose: Dict[str, float]
    timestamp: float
    has_laptop: Optional[bool] = False
    camera_mode: Optional[str] = "auto"

@app.get("/api/stats/summary")
def get_stats():
    summary = get_dashboard_summary()
    summary["live_workstations"] = get_registered_workstations()
    summary["mqtt_status"] = {
        "connected": mqtt_service.is_connected,
        "broker": MQTT_BROKER,
        "topic": MQTT_TOPIC_TELEMETRY
    }
    return summary

class DialogueFlagRequest(BaseModel):
    emp_id: str
    is_chit_chat: Optional[bool] = None
    note: Optional[str] = ""


@app.post("/api/dialogue/flag")
async def flag_employee_dialogue(req: DialogueFlagRequest, request: Request):
    """Supervisor endpoint to flag prolonged dialogue as chit-chat or work-related (not chit-chat)."""
    supervisor = request.cookies.get("smartwork_admin_email") or "Supervisor"
    result = set_dialogue_flag(
        emp_id=req.emp_id,
        is_chit_chat=req.is_chit_chat,
        flagged_by=supervisor,
        note=req.note or ""
    )
    summary = get_dashboard_summary()
    summary["live_workstations"] = get_registered_workstations()
    await broadcast_ws({
        "type": "dialogue_flag_update",
        "flag_result": result,
        "workstations": summary["live_workstations"],
        "summary": summary
    })
    return {"success": True, "flag_result": result, "summary": summary}


class EndSessionRequest(BaseModel):
    recipient_email: Optional[str] = None
    cctv_summary: Optional[Dict] = None
    session_type: Optional[str] = None


class SessionPauseRequest(BaseModel):
    paused: Optional[bool] = None


@app.get("/api/session/status")
def get_session_status():
    return {"paused": is_session_paused()}


@app.post("/api/session/pause")
async def toggle_session_pause(req: Optional[SessionPauseRequest] = None):
    last_frame_timestamps.clear()
    paused = set_session_paused(req.paused if req else None)
    await broadcast_ws({"type": "session_pause_update", "paused": paused})
    return {
        "success": True,
        "paused": paused,
        "message": "Session recording paused." if paused else "Session recording resumed."
    }

@app.post("/api/session/reset")
def reset_monitoring_session():
    last_frame_timestamps.clear()
    get_cctv_track_logger().finalize_session()
    new_start = reset_session()
    summary = get_dashboard_summary()
    summary["live_workstations"] = get_registered_workstations()
    return {"success": True, "message": "Monitoring session reset. Time starts fresh at 0.0h.", "start_time": new_start, "summary": summary}

@app.post("/api/session/end")
def end_session_and_email(request: Request, req: Optional[EndSessionRequest] = None):
    summary = get_dashboard_summary()
    workstation_active = has_workstation_session_data()
    backend_cctv = get_cctv_session_summary()
    client_cctv = req.cctv_summary if req and req.cctv_summary else None

    if client_cctv and client_cctv.get("frames", 0) > 0:
        effective_cctv = dict(client_cctv)
        if backend_cctv:
            effective_cctv.setdefault("max_people", backend_cctv.get("max_people", 0))
            effective_cctv.setdefault("interactions", backend_cctv.get("interactions", 0))
            effective_cctv.setdefault("duration_sec", backend_cctv.get("duration_sec", 0.0))
    elif backend_cctv and backend_cctv.get("frames", 0) > 0:
        effective_cctv = backend_cctv
    else:
        effective_cctv = None

    cctv_active = bool(effective_cctv and effective_cctv.get("frames", 0) > 0)
    requested_type = (req.session_type or "").strip().lower() if req and req.session_type else ""

    if cctv_active and workstation_active:
        report_mode = "both"
    elif cctv_active:
        report_mode = "cctv"
    elif workstation_active:
        report_mode = "workstation"
    elif requested_type == "cctv":
        report_mode = "cctv"
    else:
        report_mode = "workstation"

    get_cctv_track_logger().flush(timeout=2.0)
    completed_clip_dir = get_cctv_track_logger().finalize_session()

    i3d_refinement = None
    if report_mode in ("cctv", "both") and completed_clip_dir and os.path.isdir(completed_clip_dir):
        try:
            from server.post_session_i3d import PostSessionI3DRefiner
            refiner = PostSessionI3DRefiner(clip_len=16, batch_size=8)
            i3d_res = refiner.refine_session(completed_clip_dir, refine_all=False)
            tracks = i3d_res.get("tracks", {})
            refined_windows = sum(int(t.get("i3d_refined_windows", 0)) for t in tracks.values())
            if refined_windows > 0:
                window_counts: Dict[str, int] = {}
                for t in tracks.values():
                    for w in t.get("timeline", []):
                        lbl = w.get("refined_label", "")
                        if "Phone" in lbl:
                            cat = "Phone Usage"
                        elif "Talking" in lbl or "Dialogue" in lbl or "Speaking" in lbl:
                            cat = "Dialogue / Conversing"
                        elif "Reading" in lbl or "Writing" in lbl or "Book" in lbl:
                            cat = "Reading / Writing"
                        elif "Idle" in lbl or "Slouching" in lbl or "Away" in lbl:
                            cat = "Looking Away / Idle"
                        elif "Screen-facing" in lbl:
                            cat = "Screen-facing"
                        else:
                            cat = "Desk Activity (Other)"
                        window_counts[cat] = window_counts.get(cat, 0) + 1
                total_w = sum(window_counts.values())
                refined_categories = {
                    k: round((v / total_w) * 100.0, 1)
                    for k, v in sorted(window_counts.items(), key=lambda kv: kv[1], reverse=True)
                } if total_w > 0 else {}
                i3d_refinement = {
                    "backbone": i3d_res.get("backbone", "i3d_r50"),
                    "refined_windows": refined_windows,
                    "tracks_analyzed": len(tracks),
                    "categories": refined_categories,
                }
                if effective_cctv is None:
                    effective_cctv = {"frames": 0}
                effective_cctv["i3d_refinement"] = i3d_refinement
        except Exception as exc:
            print(f"[SESSION END] Post-session I3D refinement skipped: {exc}")

    target_email = (
        (req.recipient_email.strip() if req and req.recipient_email else "")
        or request.cookies.get("smartwork_admin_email", "")
        or os.getenv("ADMIN_EMAIL", "")
    ).strip()
    snapshots = get_session_screen_snapshots() if report_mode in ("workstation", "both") else []
    gmail_token = request.cookies.get("smartwork_gmail_token", "").strip() or None
    email_result = send_session_report_email(
        summary,
        recipient_email=target_email,
        gmail_access_token=gmail_token,
        snapshots=snapshots,
        cctv_summary=effective_cctv,
        report_mode=report_mode
    )
    new_start = reset_session()
    fresh_summary = get_dashboard_summary()
    fresh_summary["live_workstations"] = get_registered_workstations()
    return {
        "success": True,
        "report_mode": report_mode,
        "i3d_refinement": i3d_refinement,
        "email_result": email_result,
        "cctv_clip_session_dir": completed_clip_dir,
        "start_time": new_start,
        "summary": fresh_summary
    }


@app.post("/api/simulation/refine-session")
def refine_cctv_session_i3d(session_dir: Optional[str] = None, clip_len: int = 16, batch_size: int = 8, refine_all: bool = False):
    """Runs post-session I3D refinement on saved per-track padded crops."""
    from server.post_session_i3d import PostSessionI3DRefiner

    target_dir = session_dir or get_cctv_track_logger().get_active_session_dir()
    if not target_dir:
        clips_root = get_cctv_track_logger().clips_root
        if os.path.isdir(clips_root):
            subdirs = sorted(
                [os.path.join(clips_root, d) for d in os.listdir(clips_root) if os.path.isdir(os.path.join(clips_root, d))],
                reverse=True,
            )
            if subdirs:
                target_dir = subdirs[0]
    if not target_dir or not os.path.isdir(target_dir):
        raise HTTPException(status_code=404, detail="No recorded CCTV clip session directory found.")

    get_cctv_track_logger().flush(timeout=2.0)
    refiner = PostSessionI3DRefiner(clip_len=clip_len, batch_size=batch_size)
    return refiner.refine_session(target_dir, refine_all=refine_all)

@app.post("/api/telemetry")
async def receive_telemetry(payload: TelemetryPayload, request: Request):
    global _EDGE_INFER_URL
    if payload.node_id.startswith("pi-"):
        client_ip = request.client.host if request.client else "unknown"
        if client_ip not in ("unknown", "127.0.0.1", "::1"):
            with _EDGE_FRAME_LOCK:
                _EDGE_INFER_URL = f"http://{client_ip}:8082"
        _log_runtime_location(f"Raspberry Pi ({payload.node_id} @ {client_ip})")
    data = payload.dict()
    log_telemetry_packet(data)
    mqtt_service.publish_telemetry({**data, "_from_server": True})

    # Fetch employee name & role
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT name, role FROM employees WHERE emp_id = ?", (payload.emp_id,))
    emp_row = cur.fetchone()
    emp_name = emp_row["name"] if emp_row else payload.emp_id
    emp_role = emp_row["role"] if emp_row and "role" in emp_row.keys() else "Team Member"
    conn.close()

    # Update live telemetry cache
    live_telemetry_cache[payload.workstation_id] = {
        "workstation_id": payload.workstation_id,
        "node_id": payload.node_id,
        "emp_id": payload.emp_id,
        "emp_name": emp_name,
        "emp_role": emp_role,
        "activity_state": payload.activity_state,
        "confidence": payload.confidence,
        "duration_stats": payload.duration_stats,
        "percentages": payload.percentages,
        "head_pose": payload.head_pose,
        "has_laptop": payload.has_laptop or False,
        "camera_mode": payload.camera_mode or "auto",
        "last_update": time.time(),
        "status": "online"
    }

    alert_triggered = None
    if (payload.camera_mode or "auto") != "cctv":
        alert_triggered = _maybe_trigger_workstation_live_alerts(
            workstation_id=payload.workstation_id,
            emp_id=payload.emp_id,
            emp_name=emp_name,
            activity_state=payload.activity_state,
            confidence=payload.confidence,
            node_id=payload.node_id,
            fallback_email=(request.cookies.get("smartwork_admin_email") or "").strip(),
        )

    # Broadcast to dashboard WebSocket
    await broadcast_ws({
        "type": "telemetry_update",
        "workstation": live_telemetry_cache[payload.workstation_id],
        "workstations": get_registered_workstations(),
        "alert_triggered": alert_triggered,
    })

    return {"status": "ok", "message": "Telemetry received & logged", "alert_triggered": alert_triggered}

@app.get("/api/employees")
def list_employees():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT emp_id, name, role, department, workstation, face_enrolled, created_at FROM employees")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return {"employees": rows}

@app.get("/api/employees/embeddings")
def get_employee_embeddings():
    """Returns enrolled employee IDs, names, and 128-D SFace embeddings for edge nodes."""
    enrolled = get_enrolled_faces_dict()
    employees = [
        {
            "emp_id": emp_id,
            "name": info.get("name", emp_id),
            "role": info.get("role", "Team Member"),
            "embedding": info.get("embedding"),
        }
        for emp_id, info in enrolled.items()
        if info.get("embedding") is not None
    ]
    return {"employees": employees}

@app.delete("/api/employees/{emp_id}")
async def delete_employee_endpoint(emp_id: str):
    """
    Deletes an employee from the system, removes their facial embeddings from FaceEngine memory,
    clears workstation cache, and broadcasts live telemetry update to all connected dashboards.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT emp_id, name, workstation FROM employees WHERE emp_id = ?", (emp_id,))
    row = cur.fetchone()
    conn.close()

    if not row:
        return JSONResponse({"success": False, "error": f"Employee '{emp_id}' not found."}, status_code=404)

    emp_name = row["name"]
    ws_id = row["workstation"]

    # Delete from database
    deleted = delete_employee(emp_id)
    if not deleted:
        return JSONResponse({"success": False, "error": f"Failed to delete employee '{emp_id}'."}, status_code=500)

    # Immediately reload engine embeddings so face matching cache is wiped clean!
    reload_enrolled_faces()

    # Clear active worker cache if this employee was active
    if ws_id in workstation_active_worker:
        if workstation_active_worker[ws_id].get("emp_id") == emp_id:
            del workstation_active_worker[ws_id]

    if ws_id in live_telemetry_cache:
        if live_telemetry_cache[ws_id].get("emp_id") == emp_id:
            live_telemetry_cache[ws_id]["emp_id"] = "Unknown"
            live_telemetry_cache[ws_id]["emp_name"] = "Workstation Empty"
            live_telemetry_cache[ws_id]["emp_role"] = "--"
            live_telemetry_cache[ws_id]["activity_state"] = "Workstation Absence (Away)"

    # Broadcast updated workstation roster to dashboards
    await broadcast_ws({
        "type": "telemetry_update",
        "workstations": get_registered_workstations()
    })

    return {
        "success": True,
        "message": f"Successfully deleted employee '{emp_name}' (ID: {emp_id}). Biometric profile removed.",
        "emp_id": emp_id,
        "name": emp_name
    }

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_connections.append(websocket)
    try:
        # Send initial state
        await websocket.send_json({
            "type": "initial_state",
            "workstations": get_registered_workstations()
        })
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        if websocket in active_connections:
            try:
                active_connections.remove(websocket)
            except ValueError:
                pass
