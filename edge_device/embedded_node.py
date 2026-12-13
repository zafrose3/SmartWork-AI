"""
SmartWork AI - Embedded Node Edge Application
Runs directly on Raspberry Pi / Embedded SBC with Camera.
Processes video with YuNet + SFace + GRU Activity Classifier and dispatches telemetry.
"""

import os
import sys
import time
import argparse
import json
import math
import socket
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
import cv2
import numpy as np
import requests
from typing import Tuple, List, Dict, Optional

try:
    import paho.mqtt.client as mqtt
except Exception:
    mqtt = None

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from edge_device.face_engine import FaceEngine
from edge_device.activity_analyzer import ActivityAnalyzer, ACTIVITY_CLASSES
try:
    from edge_device.object_detector import WorkstationObjectDetector
except Exception:
    WorkstationObjectDetector = None

class EmbeddedNode:
    def __init__(
        self,
        node_id: str = "pi-node-01",
        workstation_id: str = "WS-01",
        server_url: str = "http://localhost:8000",
        camera_id: int = 0,
        demo_mode: bool = False,
        camera_mode: str = "auto",
        use_picamera: Optional[bool] = None
    ):
        self.node_id = node_id
        self.workstation_id = workstation_id
        self.server_url = server_url.rstrip("/")
        self.camera_id = camera_id
        self.demo_mode = demo_mode
        self.camera_mode = camera_mode
        self.use_picamera = use_picamera

        print(f"[EDGE NODE] Initializing SmartWork AI on {self.node_id} (Workstation {self.workstation_id}, Mode: {camera_mode})")

        # Initialize engines
        self.face_engine = FaceEngine()
        self.activity_analyzer = ActivityAnalyzer()
        self.object_detector = WorkstationObjectDetector() if WorkstationObjectDetector else None

        # Telemetry & independent video preview stream intervals
        self.telemetry_interval = 2.0  # seconds
        self.last_telemetry_sent = 0.0
        self.frame_push_interval = float(os.getenv("EDGE_STREAM_INTERVAL", "0.08"))  # ~12 FPS smooth live preview
        self.last_frame_pushed = 0.0
        self._frame_push_inflight = False
        self._stream_http = requests.Session()
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_seq = 0
        self._latest_demo_faces: List[Dict] = []
        self._latest_demo_emp: Optional[str] = None
        self._overlay_lock = threading.Lock()
        self._latest_overlay: Optional[Dict] = None
        self._yolo_lock = threading.Lock()
        self._yolo_latest_frame = None
        self._cached_detected_objects = None
        self._cached_yolo_ts = 0.0
        self._cached_yolo_gray = None
        self._stop_event = threading.Event()
        self._infer_lock = threading.Lock()
        self._cctv_infer_counter = 0
        self._cached_cctv_poses = []
        self.infer_port = int(os.getenv("EDGE_INFER_PORT", "8082"))
        self.emp_names: Dict[str, str] = {}
        self.local_db_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "edge_faces.db",
        )
        self._last_profile_sync = 0.0
        self._last_face_id_time = 0.0
        self._last_detected_emp = "Unknown"
        self._last_known_emp = "Unknown"
        self._last_known_emp_time = 0.0
        self._last_sent_state = ""
        self._empty_scan_counter = 0

        # Primary MQTT telemetry & overlay publisher (falls back to HTTP if disconnected)
        self.mqtt_broker = os.getenv("MQTT_BROKER", "broker.emqx.io")
        self.mqtt_port = int(os.getenv("MQTT_PORT", 1883))
        self.mqtt_topic = os.getenv("MQTT_TOPIC_TELEMETRY", "smartwork/telemetry")
        self.mqtt_overlay_topic = os.getenv("MQTT_TOPIC_OVERLAY", "smartwork/overlay")
        self.mqtt_cctv_response_topic = os.getenv("MQTT_TOPIC_CCTV_RESPONSE", "smartwork/cctv/response")
        self.mqtt_client = None
        self.mqtt_connected = False
        self._local_ip = self._detect_local_ip()
        self._init_mqtt()

        # Video source (MediaMTX local RTSP when available, else Picamera2 / USB camera)
        self.cap = None
        self.picam2 = None
        self.rtsp_url = os.getenv("EDGE_RTSP_URL", "rtsp://127.0.0.1:8554/cam")
        self.video_source_mode = os.getenv("EDGE_VIDEO_SOURCE", "auto").strip().lower()
        self.using_rtsp = False
        self.rtsp_ai_interval = float(os.getenv("EDGE_RTSP_AI_INTERVAL", "0.20"))
        self._last_rtsp_retrieve = 0.0
        self._rtsp_fail_count = 0
        self._overlay_push_inflight = False
        self.on_demand = os.getenv("EDGE_ON_DEMAND", "1").strip() == "1"
        self.camera_active = False
        if not self.on_demand:
            self._init_camera()
            self.camera_active = True

        # Synthetic simulation state for demo mode
        self.demo_step = 0
        self.demo_modes = [
            ("EMP001", "Screen-facing (Working)", 0.97, 10),
            ("EMP001", "Looking Away (Not Engaged)", 0.88, 6),
            ("EMP001", "Possible Interaction (Dialogue)", 0.91, 8),
            ("Unknown", "Workstation Absence (Away)", 0.95, 6),
        ]
        self.current_demo_phase = 0
        self.phase_timer = time.time()

    def _init_picamera(self) -> bool:
        """Attempts to initialize a Raspberry Pi CSI camera module via Picamera2."""
        try:
            from picamera2 import Picamera2
            cams = Picamera2.global_camera_info()
            if not cams:
                return False
            picam2 = Picamera2(self.camera_id if self.camera_id < len(cams) else 0)
            config = picam2.create_preview_configuration(
                main={"size": (640, 480), "format": "RGB888"},
                sensor={"output_size": (1296, 972)},
                buffer_count=2,
            )
            picam2.configure(config)
            picam2.start()
            self.picam2 = picam2
            print(f"[EDGE NODE] Connected Raspberry Pi CSI camera via Picamera2 ({cams[0].get('Model', 'CSI')}).")
            return True
        except Exception as exc:
            print(f"[EDGE NODE] Picamera2 unavailable or no CSI camera detected ({exc}).")
            self.picam2 = None
            return False

    def _init_rtsp(self) -> bool:
        """Connects to local MediaMTX RTSP stream so AI inference runs decoupled from WebRTC streaming."""
        try:
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
            cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                cap.release()
                return False
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ret, _ = cap.read()
            if not ret:
                cap.release()
                return False
            self.cap = cap
            self.using_rtsp = True
            print(f"[EDGE NODE] Connected to MediaMTX RTSP stream ({self.rtsp_url}) for decoupled AI inference.")
            return True
        except Exception as exc:
            print(f"[EDGE NODE] Local RTSP stream unavailable ({exc}).")
            return False

    def _init_camera(self):
        self.using_rtsp = False
        if self.demo_mode:
            print("[EDGE NODE] Running in Demo / Emulation Mode.")
            return

        if self.video_source_mode in ("auto", "rtsp"):
            if self._init_rtsp():
                return

        if self.use_picamera is not False and self._init_picamera():
            return

        if self.use_picamera is True:
            print("[WARNING] --picamera requested, but CSI camera could not be opened. Falling back to Demo Mode.")
            self.demo_mode = True
            return

        print(f"[EDGE NODE] Attempting to open OpenCV Camera ID {self.camera_id}...")
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            print(f"[WARNING] Camera {self.camera_id} could not be opened. Falling back to Demo Mode.")
            self.demo_mode = True

    def _release_camera(self):
        """Closes CSI/USB camera so hardware is idle during Boss Control standby."""
        if self.picam2 is not None:
            try:
                self.picam2.stop()
                self.picam2.close()
            except Exception:
                pass
            self.picam2 = None
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None
        self.camera_active = False
        self.using_rtsp = False
        with self._frame_lock:
            self._latest_frame = None
        with self._overlay_lock:
            self._latest_overlay = None
        with self._yolo_lock:
            self._yolo_latest_frame = None
            self._cached_detected_objects = None

    def _is_remote_enabled(self) -> bool:
        """Polls central server Boss Control state (/api/edge/status)."""
        try:
            resp = requests.get(f"{self.server_url}/api/edge/status", timeout=1.5)
            if resp.status_code == 200:
                return bool(resp.json().get("enabled", False))
        except Exception:
            pass
        return self.camera_active

    def _read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.picam2 is not None:
            try:
                frame = self.picam2.capture_array()
                if frame is not None and os.getenv("EDGE_ROTATE_180", "1").strip() == "1":
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                return (frame is not None), frame
            except Exception as exc:
                print(f"[EDGE NODE] Picamera2 capture error: {exc}")
                return False, None
        if self.cap is not None:
            if self.using_rtsp:
                # Drain RTSP packets continuously with grab() (low CPU) and only decode when AI needs a frame
                ok = self.cap.grab()
                if not ok:
                    return False, None
                now = time.time()
                if (now - self._last_rtsp_retrieve) < self.rtsp_ai_interval:
                    return True, None
                self._last_rtsp_retrieve = now
                return self.cap.retrieve()
            return self.cap.read()
        return False, None

    def _load_local_faces_db(self):
        """Loads cached employee face embeddings from local SQLite (offline fallback)."""
        try:
            conn = sqlite3.connect(self.local_db_path)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS edge_faces (
                    emp_id TEXT PRIMARY KEY,
                    name TEXT,
                    role TEXT,
                    embedding TEXT,
                    updated_at REAL
                )
                """
            )
            rows = conn.execute("SELECT emp_id, name, embedding FROM edge_faces").fetchall()
            conn.close()
            loaded = 0
            for emp_id, name, emb_json in rows:
                if not emb_json:
                    continue
                emb = json.loads(emb_json)
                self.face_engine.register_embedding(emp_id, emb)
                self.emp_names[emp_id] = name or emp_id
                loaded += 1
            if loaded:
                print(f"[EDGE NODE] Loaded {loaded} enrolled faces from local SQLite ({self.local_db_path}).")
        except Exception as e:
            print(f"[EDGE NODE] Local SQLite face cache load error: {e}")

    def _save_local_faces_db(self, employees: List[Dict]):
        """Persists synced employee embeddings into local SQLite on the Pi."""
        try:
            conn = sqlite3.connect(self.local_db_path)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS edge_faces (
                    emp_id TEXT PRIMARY KEY,
                    name TEXT,
                    role TEXT,
                    embedding TEXT,
                    updated_at REAL
                )
                """
            )
            now_ts = time.time()
            conn.execute("DELETE FROM edge_faces")
            for emp in employees:
                if not emp.get("embedding"):
                    continue
                conn.execute(
                    "INSERT INTO edge_faces (emp_id, name, role, embedding, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        emp["emp_id"],
                        emp.get("name") or emp["emp_id"],
                        emp.get("role") or "Team Member",
                        json.dumps(emp["embedding"]),
                        now_ts,
                    ),
                )
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[EDGE NODE] Local SQLite face cache save error: {e}")

    def fetch_enrolled_profiles(self):
        """Fetches enrolled employee embeddings from central VPS / server and caches in local SQLite."""
        self._last_profile_sync = time.time()
        try:
            url = f"{self.server_url}/api/employees/embeddings"
            resp = requests.get(url, timeout=3.0)
            if resp.status_code == 200:
                data = resp.json()
                employees = data.get("employees", [])
                for emp in employees:
                    if "embedding" in emp and emp["embedding"]:
                        self.face_engine.register_embedding(
                            emp["emp_id"], emp["embedding"]
                        )
                        self.emp_names[emp["emp_id"]] = emp.get("name") or emp["emp_id"]
                self._save_local_faces_db(employees)
                print(f"[EDGE NODE] Synced {len(self.face_engine.enrolled_faces)} enrolled faces from server.")
        except Exception as e:
            print(f"[EDGE NODE] Server offline or unreachable for embedding sync: {e}")

    def generate_demo_frame(self) -> Tuple[np.ndarray, List[Dict], Optional[str]]:
        """Generates realistic synthetic video frame and detections for demo testing."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        # Gradient background representing office
        for y in range(480):
            frame[y, :] = (int(30 + y * 0.08), int(35 + y * 0.08), int(45 + y * 0.06))

        # Check demo cycle phase
        phase_emp, phase_state, phase_conf, duration = self.demo_modes[self.current_demo_phase]
        if time.time() - self.phase_timer > duration:
            self.current_demo_phase = (self.current_demo_phase + 1) % len(self.demo_modes)
            self.phase_timer = time.time()

        phase_emp, phase_state, phase_conf, _ = self.demo_modes[self.current_demo_phase]

        faces = []
        if phase_state == "Screen-facing (Working)":
            # Primary face looking straight
            cx, cy = 320, 240
            cv2.circle(frame, (cx, cy), 65, (180, 150, 120), -1)
            # Eyes and nose landmarks
            landmarks = np.array([
                [cx - 20, cy - 10], [cx + 20, cy - 10],  # Eyes
                [cx, cy + 5],                            # Nose
                [cx - 15, cy + 25], [cx + 15, cy + 25]   # Mouth
            ], dtype=np.float32)
            faces.append({
                "bbox": [cx - 65, cy - 75, 130, 150],
                "landmarks": landmarks,
                "score": 0.98,
                "raw_face": np.zeros(15)
            })

        elif phase_state == "Looking Away (Not Engaged)":
            # Head turned sideways
            cx, cy = 320, 240
            cv2.circle(frame, (cx, cy), 65, (180, 150, 120), -1)
            landmarks = np.array([
                [cx - 40, cy - 10], [cx - 5, cy - 10],   # Shifted eyes
                [cx - 25, cy + 5],                       # Shifted nose
                [cx - 30, cy + 25], [cx - 5, cy + 25]
            ], dtype=np.float32)
            faces.append({
                "bbox": [cx - 65, cy - 75, 130, 150],
                "landmarks": landmarks,
                "score": 0.92,
                "raw_face": np.zeros(15)
            })

        elif phase_state == "Possible Interaction (Dialogue)":
            # Two people present
            cx1, cy1 = 230, 240
            cx2, cy2 = 410, 240
            cv2.circle(frame, (cx1, cy1), 60, (180, 150, 120), -1)
            cv2.circle(frame, (cx2, cy2), 60, (160, 170, 140), -1)
            lm1 = np.array([[cx1 - 15, cy1 - 10], [cx1 + 15, cy1 - 10], [cx1 + 8, cy1 + 5], [cx1 - 10, cy1 + 25], [cx1 + 15, cy1 + 25]], dtype=np.float32)
            lm2 = np.array([[cx2 - 15, cy2 - 10], [cx2 + 15, cy2 - 10], [cx2 - 8, cy2 + 5], [cx2 - 15, cy2 + 25], [cx2 + 10, cy2 + 25]], dtype=np.float32)
            faces.append({"bbox": [cx1 - 60, cy1 - 70, 120, 140], "landmarks": lm1, "score": 0.95, "raw_face": np.zeros(15)})
            faces.append({"bbox": [cx2 - 60, cy2 - 70, 120, 140], "landmarks": lm2, "score": 0.94, "raw_face": np.zeros(15)})

        # Workstation Absence has 0 faces
        return frame, faces, phase_emp

    def _detect_local_ip(self) -> Optional[str]:
        """Resolves this edge node's LAN IP so MQTT payloads advertise the Pi inference host."""
        try:
            parsed = urlparse(self.server_url)
            host = parsed.hostname or "8.8.8.8"
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect((host, port))
                ip = sock.getsockname()[0]
                if ip and not ip.startswith("127."):
                    return ip
        except Exception:
            pass
        return None

    def _publish_mqtt_json(self, topic: str, payload: Dict, qos: int = 0) -> bool:
        """Publishes a JSON payload to MQTT; returns True if queued successfully."""
        if self.mqtt_client is None or not self.mqtt_connected:
            return False
        try:
            info = self.mqtt_client.publish(topic, json.dumps(payload), qos=qos)
            return info.rc == 0
        except Exception as e:
            print(f"[EDGE NODE] MQTT publish to {topic} failed: {e}")
            return False

    def _init_mqtt(self):
        """Initializes background MQTT client for scalable edge-to-broker telemetry & overlays."""
        if mqtt is None:
            print("[EDGE NODE] paho-mqtt not installed; using HTTP fallback.")
            return
        try:
            client_id = f"smartwork-{self.node_id}-{int(time.time() * 1000) % 100000}"
            if hasattr(mqtt, "CallbackAPIVersion"):
                client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
            else:
                client = mqtt.Client(client_id=client_id)

            def on_connect(_c, _u, _f, rc, _props=None):
                if rc == 0 or getattr(rc, "value", None) == 0:
                    self.mqtt_connected = True
                    print(
                        f"[EDGE NODE] MQTT connected to {self.mqtt_broker}:{self.mqtt_port} "
                        f"(telemetry: {self.mqtt_topic}, overlay: {self.mqtt_overlay_topic})."
                    )

            def on_disconnect(_c, _u, _f, _rc=None, _props=None):
                self.mqtt_connected = False

            client.on_connect = on_connect
            client.on_disconnect = on_disconnect
            client.connect_async(self.mqtt_broker, self.mqtt_port, keepalive=60)
            client.loop_start()
            self.mqtt_client = client
        except Exception as e:
            print(f"[EDGE NODE] MQTT init failed ({e}); using HTTP fallback.")

    def send_telemetry(self, emp_id: str, analysis: Dict):
        """Sends JSON telemetry over MQTT as primary (with HTTP /api/telemetry fallback)."""
        payload = {
            "node_id": str(self.node_id),
            "workstation_id": str(self.workstation_id),
            "emp_id": str(emp_id),
            "activity_state": str(analysis["current_state"]),
            "confidence": float(analysis["confidence"]),
            "duration_stats": {str(k): float(v) for k, v in analysis["duration_stats"].items()},
            "percentages": {str(k): float(v) for k, v in analysis["percentages"].items()},
            "total_tracked_seconds": float(analysis["total_tracked_seconds"]),
            "head_pose": {str(k): float(v) for k, v in analysis["head_pose"].items()},
            "has_laptop": bool(analysis.get("has_laptop", False)),
            "camera_mode": str(analysis.get("camera_mode", "auto")),
            "infer_port": int(self.infer_port),
            "timestamp": time.time(),
        }
        if self._local_ip:
            payload["pi_ip"] = self._local_ip

        if self._publish_mqtt_json(self.mqtt_topic, payload, qos=0):
            return

        try:
            url = f"{self.server_url}/api/telemetry"
            resp = requests.post(url, json=payload, timeout=3.0)
            if resp.status_code == 200:
                return
            print(f"[EDGE NODE] HTTP /api/telemetry fallback returned {resp.status_code}: {resp.text[:120]}")
        except Exception as e:
            print(f"[EDGE NODE] Both MQTT and HTTP /api/telemetry failed: {e}")

    def push_annotated_frame(self, frame: np.ndarray):
        """Pushes a lightweight 480x360 JPEG preview frame asynchronously to the server."""
        now = time.time()
        if self._frame_push_inflight or (now - self.last_frame_pushed) < self.frame_push_interval:
            return
        preview = cv2.resize(frame, (480, 360))
        ok, buf = cv2.imencode(".jpg", preview, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
        if not ok:
            return
        jpeg_bytes = buf.tobytes()
        self.last_frame_pushed = now
        self._frame_push_inflight = True

        def _send():
            try:
                self._stream_http.post(
                    f"{self.server_url}/api/edge/frame",
                    params={"node_id": self.node_id},
                    data=jpeg_bytes,
                    headers={"Content-Type": "image/jpeg"},
                    timeout=1.5,
                )
            except Exception:
                pass
            finally:
                self._frame_push_inflight = False

        threading.Thread(target=_send, daemon=True).start()

    def push_overlay_metadata(
        self,
        frame_shape: Tuple[int, ...],
        overlay_state: Dict,
        activity_state: str,
        confidence: float,
        force: bool = False,
    ):
        """Pushes lightweight AI bounding boxes/name JSON so browser draws overlays over WebRTC <video>."""
        if self._overlay_push_inflight and not force:
            return
        h, w = frame_shape[:2]
        bgr = overlay_state.get("box_color", (0, 220, 0))
        color_hex = f"#{int(bgr[2]):02x}{int(bgr[1]):02x}{int(bgr[0]):02x}"
        detected_objects = overlay_state.get("detected_objects") or {}
        payload = {
            "node_id": self.node_id,
            "workstation_id": self.workstation_id,
            "stream_mode": "webrtc" if self.using_rtsp else "mjpeg",
            "frame_width": int(w),
            "frame_height": int(h),
            "display_name": str(overlay_state.get("display_name", "Unknown")),
            "activity_state": str(activity_state),
            "confidence": float(confidence),
            "color_hex": color_hex,
            "faces": [
                {"bbox": [int(v) for v in f["bbox"]]}
                for f in (overlay_state.get("faces") or [])
                if f.get("bbox") is not None
            ],
            "person_boxes": [
                [int(v) for v in pb]
                for pb in ((detected_objects.get("person_boxes") or [])[:1])
            ],
            "objects": [
                {
                    "label": str(obj.get("label", "")),
                    "box": [int(v) for v in obj["box"]],
                    "confidence": float(obj.get("confidence", 0.0)),
                }
                for obj in (detected_objects.get("objects") or [])
                if obj.get("label") != "person" and obj.get("box") is not None
            ],
            "infer_port": int(self.infer_port),
            "timestamp": time.time(),
        }
        if self._local_ip:
            payload["pi_ip"] = self._local_ip
        self._overlay_push_inflight = True

        def _send_meta():
            try:
                if self._publish_mqtt_json(self.mqtt_overlay_topic, payload, qos=0):
                    return
                self._stream_http.post(
                    f"{self.server_url}/api/edge/overlay",
                    json=payload,
                    timeout=1.2,
                )
            except Exception:
                pass
            finally:
                self._overlay_push_inflight = False

        threading.Thread(target=_send_meta, daemon=True).start()

    def _draw_overlays(self, frame: np.ndarray, overlay: Dict) -> np.ndarray:
        """Draws the latest AI face/object bounding boxes and top banner onto a frame."""
        box_color = overlay.get("box_color", (120, 120, 120))
        display_name = overlay.get("display_name", "Unknown")
        badge_title = overlay.get("badge_title", "Workstation Standby")
        faces = overlay.get("faces") or []
        detected_objects = overlay.get("detected_objects")

        if detected_objects and "objects" in detected_objects:
            for obj in detected_objects["objects"]:
                if obj.get("label") == "person":
                    continue
                ox, oy, ow, oh = obj["box"]
                is_ph = obj["label"] == "cell phone"
                ocolor = (0, 0, 255) if is_ph else (255, 180, 0)
                cv2.rectangle(frame, (ox, oy), (ox + ow, oy + oh), ocolor, 2)
                cv2.putText(
                    frame,
                    f"{obj['label'].capitalize()} {obj['confidence']:.2f}",
                    (ox, max(15, oy - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    ocolor,
                    1,
                )

        for f in faces:
            x, y, w, h = f["bbox"]
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
            cv2.putText(
                frame,
                display_name,
                (x, max(22, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2,
                cv2.LINE_AA,
            )

        return frame

    def _start_inference_server(self):
        """Exposes /infer/health and /infer/cctv-frame on port 8082 so /simulation offloads CCTV AI to the Pi."""
        node = self

        class _InferHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                req_path = self.path.split("?")[0]
                if req_path == "/infer/health":
                    body = json.dumps({"ok": True, "node_id": node.node_id}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif req_path == "/infer/snapshot":
                    with node._frame_lock:
                        fr = None if node._latest_frame is None else node._latest_frame.copy()
                    if fr is None:
                        self.send_response(503)
                        self.end_headers()
                        return
                    ok, buf = cv2.imencode(".jpg", fr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if not ok:
                        self.send_response(500)
                        self.end_headers()
                        return
                    body = buf.tobytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                path = self.path.split("?")[0]
                if path == "/infer/reset-cctv":
                    with node._infer_lock:
                        if node.object_detector:
                            node.object_detector.reset_tracker()
                        node.activity_analyzer.reset_cctv_state()
                        node._cctv_infer_counter = 0
                        node._cached_cctv_poses = []
                    body = json.dumps({"success": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path != "/infer/cctv-frame":
                    self.send_response(404)
                    self.end_headers()
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length) if length > 0 else b""
                    nparr = np.frombuffer(raw, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError("Invalid JPEG frame")
                    h, w = frame.shape[:2]
                    with node._infer_lock:
                        detected_objects = (
                            node.object_detector.detect(frame, conf_threshold=0.25, cctv_mode=True)
                            if node.object_detector
                            else {"has_person": False, "has_phone": False, "has_laptop": False, "person_boxes": [], "objects": []}
                        )
                        node._cctv_infer_counter += 1
                        if node.object_detector and (node._cctv_infer_counter % 5 == 1 or not node._cached_cctv_poses):
                            node._cached_cctv_poses = node.object_detector.detect_poses(frame, conf_threshold=0.25)
                        cctv_scene = node.activity_analyzer.analyze_cctv_scene(
                            (h, w),
                            detected_objects=detected_objects,
                            identified_faces=[],
                            fallback_worker=None,
                            poses=node._cached_cctv_poses,
                            is_talking=False,
                        )
                    request_id = (self.headers.get("X-Request-Id") or "").strip()
                    result_obj = {
                        "success": True,
                        "request_id": request_id,
                        "node_id": node.node_id,
                        "detected_objects": detected_objects,
                        "cctv_scene": cctv_scene,
                    }
                    if request_id and node.mqtt_client is not None and node.mqtt_connected:
                        try:
                            info = node.mqtt_client.publish(
                                node.mqtt_cctv_response_topic,
                                json.dumps(result_obj),
                                qos=1,
                            )
                            if info.rc == 0:
                                ack = json.dumps({
                                    "success": True,
                                    "via": "mqtt",
                                    "request_id": request_id,
                                }).encode("utf-8")
                                self.send_response(200)
                                self.send_header("Content-Type", "application/json")
                                self.send_header("Content-Length", str(len(ack)))
                                self.end_headers()
                                self.wfile.write(ack)
                                return
                        except Exception as mqtt_exc:
                            print(f"[EDGE NODE] CCTV MQTT response failed ({mqtt_exc}); falling back to HTTP.")
                    payload = json.dumps(result_obj).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except Exception as exc:
                    err = json.dumps({"success": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)

        try:
            srv = ThreadingHTTPServer(("0.0.0.0", self.infer_port), _InferHandler)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            print(f"[EDGE NODE] Pi CCTV inference offload server listening on port {self.infer_port}")
        except Exception as e:
            print(f"[EDGE NODE] Inference offload server start failed: {e}")

    @staticmethod
    def _enhance_lowlight(frame: np.ndarray) -> np.ndarray:
        """Lifts shadowed/backlit faces and silhouettes using LAB CLAHE."""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @staticmethod
    def _scale_faces_x2(faces: List[Dict]) -> List[Dict]:
        for f in faces:
            bx, by, bw, bh = f["bbox"]
            f["bbox"] = [bx * 2, by * 2, bw * 2, bh * 2]
            if f.get("landmarks") is not None:
                f["landmarks"] = np.array(f["landmarks"], dtype=np.float32) * 2.0
            if f.get("raw_face") is not None:
                f["raw_face"] = f["raw_face"] * 2.0
        return faces

    def _start_yolo_worker(self):
        """Runs YOLOv8n object detection asynchronously so the camera loop never stalls."""
        if not self.object_detector:
            return

        def _worker():
            yolo_interval = float(os.getenv("EDGE_YOLO_INTERVAL", "0.8"))
            while not self._stop_event.is_set():
                if not self.camera_active:
                    time.sleep(0.15)
                    continue
                with self._yolo_lock:
                    fr = self._yolo_latest_frame
                    self._yolo_latest_frame = None
                if fr is None:
                    time.sleep(0.05)
                    continue
                try:
                    capture_ts = time.time()
                    fr_gray_small = cv2.cvtColor(cv2.resize(fr, (320, 240)), cv2.COLOR_BGR2GRAY)
                    res = self.object_detector.detect(fr, conf_threshold=0.18)
                    if not res.get("has_person"):
                        mean_luma = float(fr_gray_small.mean())
                        if mean_luma < 105.0:
                            res = self.object_detector.detect(self._enhance_lowlight(fr), conf_threshold=0.18)
                    with self._yolo_lock:
                        self._cached_detected_objects = res
                        self._cached_yolo_ts = capture_ts
                        self._cached_yolo_gray = fr_gray_small
                except Exception as exc:
                    print(f"[EDGE NODE] YOLO worker error: {exc}")
                time.sleep(yolo_interval)

        threading.Thread(target=_worker, daemon=True).start()

    def _run_ai_inference_step(
        self,
        frame: np.ndarray,
        demo_faces: Optional[List[Dict]] = None,
        demo_emp: Optional[str] = None,
    ):
        """Runs face detection/recognition, activity classification, and telemetry on a frame."""
        detected_objects = None
        infer_frame = frame
        if self.demo_mode:
            faces = demo_faces or []
            detected_emp = demo_emp
        else:
            if (time.time() - self._last_profile_sync) >= 30.0:
                self.fetch_enrolled_profiles()

            if self.object_detector:
                with self._yolo_lock:
                    self._yolo_latest_frame = frame.copy()
                    detected_objects = self._cached_detected_objects
                    yolo_ts = self._cached_yolo_ts
                    yolo_gray = self._cached_yolo_gray
            else:
                yolo_ts = 0.0
                yolo_gray = None

            # Downscale to 320x240 for fast YuNet (~200ms on Pi 3B), then scale coords back.
            # Retry on CLAHE-320 only when dark/backlit, and full 640x480 only when a person is present or every 4th scan.
            small = cv2.resize(frame, (320, 240))
            faces = self.face_engine.detect_faces(small)
            used_full_frame = False
            if faces:
                self._scale_faces_x2(faces)
                self._empty_scan_counter = 0
            else:
                has_cached_person = bool((detected_objects or {}).get("has_person"))
                mean_luma = float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())
                if mean_luma < 115.0:
                    small_enh = self._enhance_lowlight(small)
                    faces = self.face_engine.detect_faces(small_enh)
                    if faces:
                        self._scale_faces_x2(faces)
                        infer_frame = self._enhance_lowlight(frame)
                        self._empty_scan_counter = 0
                if not faces:
                    self._empty_scan_counter += 1
                    if has_cached_person or (self._empty_scan_counter % 8 == 0):
                        faces = self.face_engine.detect_faces(frame)
                        used_full_frame = bool(faces)
                        if faces:
                            self._empty_scan_counter = 0

            # If no face is visible, immediately invalidate stale cached YOLO person_boxes
            # when the cached result is >3.5s old OR pixels inside the cached box changed (worker left).
            if not faces and detected_objects and detected_objects.get("has_person"):
                age_yolo = time.time() - yolo_ts
                stale = age_yolo > 3.5
                if not stale and yolo_gray is not None:
                    cur_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    pboxes = detected_objects.get("person_boxes") or []
                    still_occupied = False
                    for pb in pboxes:
                        x1 = max(0, min(319, int(pb[0] // 2)))
                        y1 = max(0, min(239, int(pb[1] // 2)))
                        x2 = max(x1 + 1, min(320, int((pb[0] + pb[2]) // 2)))
                        y2 = max(y1 + 1, min(240, int((pb[1] + pb[3]) // 2)))
                        roi_diff = float(np.mean(cv2.absdiff(cur_gray[y1:y2, x1:x2], yolo_gray[y1:y2, x1:x2])))
                        if roi_diff <= 20.0:
                            still_occupied = True
                            break
                    if not still_occupied:
                        stale = True
                if stale:
                    detected_objects = {
                        **detected_objects,
                        "has_person": False,
                        "person_boxes": [],
                        "objects": [o for o in (detected_objects.get("objects") or []) if o.get("label") != "person"],
                    }

            person_boxes_cached = (detected_objects or {}).get("person_boxes") or []
            now_id = time.time()

            if faces:
                if self._last_detected_emp == "Unknown" or (now_id - self._last_face_id_time) >= 1.5:
                    if used_full_frame:
                        full_faces = faces
                    else:
                        full_faces = self.face_engine.detect_faces(infer_frame)
                    id_target = max(full_faces, key=lambda f: f["bbox"][2] * f["bbox"][3]) if full_faces else max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
                    feature = self.face_engine.extract_feature(infer_frame, id_target["raw_face"])
                    emp_match, _ = self.face_engine.identify_face(feature)
                    self._last_face_id_time = now_id
                    if emp_match != "Unknown":
                        self._last_detected_emp = emp_match
                        self._last_known_emp = emp_match
                        self._last_known_emp_time = now_id
                    elif self._last_known_emp != "Unknown" and (now_id - self._last_known_emp_time) <= 6.0:
                        self._last_detected_emp = self._last_known_emp
                    else:
                        self._last_detected_emp = "Unknown"
                detected_emp = self._last_detected_emp
            elif person_boxes_cached and self._last_known_emp != "Unknown" and (now_id - self._last_known_emp_time) <= 10.0:
                # Worker turned sharply sideways/down while still seated at desk: retain last matched identity
                detected_emp = self._last_known_emp
                self._last_detected_emp = self._last_known_emp
            else:
                detected_emp = "Unknown"
                self._last_detected_emp = "Unknown"

        person_boxes = (detected_objects or {}).get("person_boxes") or []
        analysis = self.activity_analyzer.analyze_frame(
            faces=faces,
            frame_shape=infer_frame.shape[:2],
            frame=infer_frame,
            external_person_count=max(len(faces), len(person_boxes)),
            detected_objects=detected_objects,
            camera_mode=self.camera_mode,
        )

        state = analysis["current_state"]
        now = time.time()
        state_changed = bool(self._last_sent_state and state != self._last_sent_state)
        conf = analysis["confidence"]
        display_name = self.emp_names.get(detected_emp, detected_emp)

        if "Doomscrolling" in state or "Phone" in state:
            box_color = (0, 0, 255)
            badge_title = f"{display_name} (Phone Distracted) {conf:.2f}"
        elif "Screen-facing" in state:
            box_color = (0, 220, 0)
            badge_title = f"{display_name} (Screen-facing) {conf:.2f}"
        elif "Chit-Chat" in state or "Dialogue" in state or "Conversing" in state or "Interaction" in state:
            box_color = (180, 0, 220)
            badge_title = f"{display_name} | Dialogue {conf:.2f}"
        elif "Looking Away" in state:
            box_color = (0, 215, 255)
            badge_title = f"{display_name} (Looking Away) {conf:.2f}"
        else:
            box_color = (120, 120, 120)
            badge_title = "Workstation Absence (Away)"

        overlay_payload = {
            "faces": faces,
            "box_color": box_color,
            "display_name": display_name,
            "badge_title": badge_title,
            "detected_objects": detected_objects,
        }
        with self._overlay_lock:
            self._latest_overlay = overlay_payload
        self.push_overlay_metadata(frame.shape, overlay_payload, state, conf, force=state_changed)

        if state_changed or (now - self.last_telemetry_sent >= self.telemetry_interval):
            self.send_telemetry(detected_emp or "Unknown", analysis)
            self.last_telemetry_sent = now
            self._last_sent_state = state

    def _start_ai_worker(self):
        """Runs AI inference in its own thread so video capture/streaming never waits for AI."""
        def _worker():
            last_seq = 0
            while not self._stop_event.is_set():
                if not self.camera_active:
                    time.sleep(0.15)
                    continue
                with self._frame_lock:
                    if self._latest_frame is None or self._latest_frame_seq == last_seq:
                        frame = None
                    else:
                        frame = self._latest_frame.copy()
                        last_seq = self._latest_frame_seq
                        demo_faces = list(self._latest_demo_faces)
                        demo_emp = self._latest_demo_emp
                if frame is None:
                    time.sleep(0.02)
                    continue
                try:
                    self._run_ai_inference_step(frame, demo_faces=demo_faces, demo_emp=demo_emp)
                except Exception as exc:
                    print(f"[EDGE NODE] AI worker error: {exc}")
                    time.sleep(0.1)

        threading.Thread(target=_worker, daemon=True).start()

    def run(self, show_ui: bool = True):
        print(f"[EDGE NODE] SmartWork AI loop started on {self.node_id}. Press 'q' to stop.")
        self._load_local_faces_db()
        self.fetch_enrolled_profiles()
        self._start_inference_server()
        self._start_yolo_worker()
        self._start_ai_worker()

        try:
            last_ctrl_check = 0.0
            while not self._stop_event.is_set():
                if self.on_demand:
                    now_ctrl = time.time()
                    if (now_ctrl - last_ctrl_check) >= 1.0:
                        last_ctrl_check = now_ctrl
                        want_active = self._is_remote_enabled()
                        if want_active and not self.camera_active:
                            print("[EDGE NODE] Boss Control ON -> Opening Pi camera...")
                            self._init_camera()
                            self.camera_active = True
                        elif not want_active and self.camera_active:
                            print("[EDGE NODE] Boss Control OFF -> Releasing Pi camera (Standby).")
                            self._release_camera()
                    if not self.camera_active:
                        time.sleep(0.5)
                        continue

                if self.demo_mode:
                    frame, demo_faces, demo_emp = self.generate_demo_frame()
                else:
                    ret, frame = self._read_frame()
                    if not ret:
                        if self.using_rtsp:
                            self._rtsp_fail_count += 1
                            if self._rtsp_fail_count >= 10:
                                print("[EDGE NODE] RTSP stream stalled; reconnecting to MediaMTX...")
                                if self.cap is not None:
                                    try:
                                        self.cap.release()
                                    except Exception:
                                        pass
                                    self.cap = None
                                self._rtsp_fail_count = 0
                                time.sleep(0.5)
                                self._init_rtsp()
                            else:
                                time.sleep(0.05)
                        else:
                            print("[EDGE NODE] Failed to grab frame.")
                            time.sleep(0.1)
                        continue
                    self._rtsp_fail_count = 0
                    if frame is None:
                        # RTSP packet drained without decode this tick; yield briefly
                        time.sleep(0.01)
                        continue
                    demo_faces, demo_emp = [], None

                with self._frame_lock:
                    self._latest_frame = frame
                    self._latest_frame_seq += 1
                    self._latest_demo_faces = demo_faces
                    self._latest_demo_emp = demo_emp

                with self._overlay_lock:
                    overlay_state = self._latest_overlay

                if self.using_rtsp and not show_ui:
                    # MediaMTX handles live H.264 WebRTC streaming to browser; no MJPEG push needed
                    time.sleep(0.01)
                else:
                    display_frame = frame.copy() if overlay_state else frame
                    if overlay_state:
                        self._draw_overlays(display_frame, overlay_state)
                    if not self.using_rtsp:
                        self.push_annotated_frame(display_frame)

                    if show_ui:
                        cv2.imshow(f"SmartWork AI Edge - {self.node_id}", display_frame)
                        key = cv2.waitKey(15) & 0xFF
                        if key == ord('q'):
                            break
                    else:
                        time.sleep(0.02)

        finally:
            self._stop_event.set()
            try:
                self._stream_http.close()
            except Exception:
                pass
            if self.mqtt_client is not None:
                try:
                    self.mqtt_client.loop_stop()
                    self.mqtt_client.disconnect()
                except Exception:
                    pass
            if self.picam2 is not None:
                try:
                    self.picam2.stop()
                    self.picam2.close()
                except Exception:
                    pass
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()
            print("[EDGE NODE] Stopped cleanly.")


def main():
    parser = argparse.ArgumentParser(description="SmartWork AI Embedded Node")
    parser.add_argument("--node-id", default="pi-node-01", help="Unique edge device identifier")
    parser.add_argument("--workstation-id", default="WS-01", help="Workstation ID (e.g., WS-01)")
    parser.add_argument("--server-url", default="http://localhost:8000", help="Central VPS / Server API URL")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--camera-mode", choices=["auto", "webcam", "cctv"], default="auto", help="Camera mounting angle mode (auto, webcam, cctv)")
    parser.add_argument("--picamera", action="store_true", help="Force Raspberry Pi CSI camera via Picamera2")
    parser.add_argument("--demo", action="store_true", help="Run with simulated video stream and activity cycles")
    parser.add_argument("--headless", action="store_true", help="Run without graphical window (for headless Pi)")

    args = parser.parse_args()

    node = EmbeddedNode(
        node_id=args.node_id,
        workstation_id=args.workstation_id,
        server_url=args.server_url,
        camera_id=args.camera,
        demo_mode=args.demo,
        camera_mode=args.camera_mode,
        use_picamera=True if args.picamera else None
    )
    node.run(show_ui=not args.headless)

if __name__ == "__main__":
    main()
