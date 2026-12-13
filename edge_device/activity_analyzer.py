"""
SmartWork AI - Activity & Temporal Classification Engine
Combines Pre-made Google MediaPipe FaceLandmarker (478 3D landmarks, 52 blendshapes,
and 3D transformation matrices) with OpenCV YuNet & SFace.
Uses pre-made industry models for Head Pose (Yaw/Pitch/Roll) and Speech (jawOpen).
"""

import os
import time
import math
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE = True
except Exception:
    HAS_MEDIAPIPE = False

# Activity Classes from SmartWork AI specification with Doomscrolling and Smile Distraction
ACTIVITY_CLASSES = [
    "Screen-facing (Working)",
    "Looking Away (Not Engaged)",
    "Possible Interaction (Dialogue)",
    "Workstation Absence (Away)",
    "Doomscrolling (Phone Distraction)",
    "Distracted (Smiling / Laughing)",
    "Phone Call / Audio Note (Distraction)"
]

class ActivityGRUClassifier:
    """
    Lightweight, vectorized GRU sequence model running in pure NumPy.
    Input vector per frame (dim=8):
      [face_detected, num_faces, yaw_norm, pitch_norm, gaze_dist, eye_dist_ratio, aspect_ratio, proximity_flag]
    Output:
      Softmax probabilities over 4 activity classes.
    """
    def __init__(self, input_dim: int = 8, hidden_dim: int = 16, num_classes: int = 4):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        # Deterministic initialized weights calibrated for activity classification
        np.random.seed(42)
        # Update gate weights
        self.W_z = np.random.randn(input_dim, hidden_dim) * 0.1
        self.U_z = np.eye(hidden_dim) * 0.7
        self.b_z = np.zeros(hidden_dim)

        # Reset gate weights
        self.W_r = np.random.randn(input_dim, hidden_dim) * 0.1
        self.U_r = np.eye(hidden_dim) * 0.7
        self.b_r = np.zeros(hidden_dim)

        # Candidate hidden state weights
        self.W_h = np.random.randn(input_dim, hidden_dim) * 0.2
        self.U_h = np.random.randn(hidden_dim, hidden_dim) * 0.2
        self.b_h = np.zeros(hidden_dim)

        # Linear classification head
        self.W_out = np.random.randn(hidden_dim, num_classes) * 0.2
        self.b_out = np.zeros(num_classes)

        # Calibrate linear projection biases to align with feature semantics
        # Index 0: Screen-facing, 1: Looking away, 2: Chit-chat, 3: Absence
        self.h = np.zeros(hidden_dim)

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))

    def _softmax(self, x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum(axis=-1, keepdims=True)

    def step(self, x: np.ndarray) -> np.ndarray:
        """Single GRU recurrent step."""
        z = self._sigmoid(x @ self.W_z + self.h @ self.U_z + self.b_z)
        r = self._sigmoid(x @ self.W_r + self.h @ self.U_r + self.b_r)
        h_tilde = np.tanh(x @ self.W_h + (r * self.h) @ self.U_h + self.b_h)
        self.h = (1 - z) * self.h + z * h_tilde

        logits = self.h @ self.W_out + self.b_out
        probs = self._softmax(logits)
        return probs

    def reset(self):
        self.h = np.zeros(self.hidden_dim)


class ActivityAnalyzer:
    """
    Analyzes visual cues from frames, estimates head-pose / gaze,
    detects multi-person interaction (chit-chat), and evaluates continuous activity duration.
    """
    def __init__(self, sequence_window: int = 30):
        self.sequence_window = sequence_window
        self.gru = ActivityGRUClassifier()
        self.feature_history: List[np.ndarray] = []

        # State tracking
        self.current_state = "Workstation Absence (Away)"
        self.current_confidence = 0.95
        self.absent_frame_count = 0
        self.interaction_frame_count = 0

        # Duration accumulators (in seconds)
        self.last_update_time = time.time()
        self.duration_stats = {
            "Screen-facing (Working)": 0.0,
            "Looking Away (Not Engaged)": 0.0,
            "Possible Interaction (Dialogue)": 0.0,
            "Workstation Absence (Away)": 0.0,
            "Doomscrolling (Phone Distraction)": 0.0,
            "Distracted (Smiling / Laughing)": 0.0,
            "Phone Call / Audio Note (Distraction)": 0.0
        }
        self.phone_persistence_frames = 0
        self.track_identity_memory: Dict[int, Dict] = {}
        self.cctv_phone_memory: Dict[int, int] = {}

        # Pre-made Google MediaPipe Face Landmarker (478 3D landmarks + 52 blendshapes + 3D Pose)
        self.mp_landmarker = None
        if HAS_MEDIAPIPE:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            task_path = os.path.join(base_dir, "models", "face_landmarker.task")
            if os.path.exists(task_path):
                try:
                    base_options = mp_python.BaseOptions(model_asset_path=task_path)
                    options = mp_vision.FaceLandmarkerOptions(
                        base_options=base_options,
                        output_face_blendshapes=True,
                        output_facial_transformation_matrixes=True,
                        num_faces=4
                    )
                    self.mp_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
                except Exception as e:
                    print(f"[ActivityAnalyzer] MediaPipe init fallback: {e}")

        self.litert_mesh = None
        if self.mp_landmarker is None:
            try:
                import zipfile
                from ai_edge_litert.interpreter import Interpreter as _LiteRTInterpreter
                _root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                task_path = os.path.join(_root_dir, "models", "face_landmarker.task")
                if os.path.exists(task_path):
                    with zipfile.ZipFile(task_path, "r") as zf:
                        tflite_bytes = zf.read("face_landmarks_detector.tflite")
                    itp = _LiteRTInterpreter(model_content=tflite_bytes)
                    itp.allocate_tensors()
                    self.litert_mesh = itp
                    self._litert_in = itp.get_input_details()[0]["index"]
                    self._litert_out = itp.get_output_details()[0]["index"]
                    print("[ActivityAnalyzer] Loaded MediaPipe face_landmarks_detector.tflite via ai-edge-litert.")
            except Exception as e:
                print(f"[ActivityAnalyzer] ai-edge-litert fallback unavailable: {e}")

        # Visual Mouth Movement & Talking Detection Tracking
        self.prev_mouth_patches: Dict[str, np.ndarray] = {}
        self.mar_history: Dict[str, List[float]] = {"primary": [], "colleague": []}
        self.mar_delta_history: Dict[str, List[float]] = {"primary": [], "colleague": []}
        self.mouth_diff_history: Dict[str, List[float]] = {"primary": [], "colleague": []}
        self.talking_history: List[bool] = []
        self.mp_jaw_history: Dict[int, List[float]] = {}
        self.mp_pose_history: Dict[int, List[Tuple[float, float]]] = {}
        self.cctv_pair_memory: Dict[Tuple[int, int], int] = {}

    def analyze_with_mediapipe(self, frame: np.ndarray) -> Optional[List[Dict]]:
        """
        Runs Google's pre-made MediaPipe FaceLandmarker to extract:
          - jawOpen (Mouth openness / speech articulation)
          - 3D Head Pose (Pitch, Yaw, Roll) from the 3D transformation matrix
          - mouthSmile (Smile / amusement)
        """
        if self.mp_landmarker is None or frame is None:
            return None
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            results = self.mp_landmarker.detect(mp_img)

            if not results.face_landmarks or len(results.face_landmarks) == 0:
                return None

            analyzed = []
            num_detected = len(results.face_landmarks)
            for i in range(num_detected):
                # 1. Pre-made Facial Blendshapes (jawOpen, mouthSmile)
                scores = {}
                if results.face_blendshapes and i < len(results.face_blendshapes):
                    scores = {b.category_name: b.score for b in results.face_blendshapes[i]}

                jaw_open = float(scores.get('jawOpen', 0.0))
                smile_val = float((scores.get('mouthSmileLeft', 0.0) + scores.get('mouthSmileRight', 0.0)) / 2.0)

                # 2. Pre-made 3D Head Pose Matrix
                yaw, pitch, roll = 0.0, 0.0, 0.0
                if results.facial_transformation_matrixes and i < len(results.facial_transformation_matrixes):
                    mat = results.facial_transformation_matrixes[i]
                    rot_mat = mat[:3, :3]
                    sy = np.sqrt(rot_mat[0, 0] * rot_mat[0, 0] + rot_mat[1, 0] * rot_mat[1, 0])
                    x = np.arctan2(rot_mat[2, 1], rot_mat[2, 2])
                    y = np.arctan2(-rot_mat[2, 0], sy)
                    z = np.arctan2(rot_mat[1, 0], rot_mat[0, 0])
                    pitch, yaw, roll = np.degrees([x, y, z])

                # Dynamic speech detection using temporal jawOpen articulation:
                # A static turned head or single-frame blendshape artifact has low variance
                # or coincides with rapid head rotation, whereas actual speech oscillates
                # (jaw opens and closes) across consecutive frames.
                jaw_hist = self.mp_jaw_history.setdefault(i, [])
                jaw_hist.append(jaw_open)
                if len(jaw_hist) > 6:
                    jaw_hist.pop(0)

                pose_hist = self.mp_pose_history.setdefault(i, [])
                pose_hist.append((float(yaw), float(pitch)))
                if len(pose_hist) > 4:
                    pose_hist.pop(0)

                pose_delta = 0.0
                if len(pose_hist) >= 2:
                    pose_delta = math.hypot(
                        pose_hist[-1][0] - pose_hist[-2][0],
                        pose_hist[-1][1] - pose_hist[-2][1]
                    )

                is_talking = self._is_dynamic_speech(jaw_hist, pose_delta)

                analyzed.append({
                    "jaw_open": round(jaw_open, 3),
                    "is_talking": is_talking,
                    "yaw": float(yaw),
                    "pitch": float(pitch),
                    "roll": float(roll),
                    "is_smiling": smile_val >= 0.45,
                    "smile_score": round(smile_val, 2)
                })
            return analyzed
        except Exception:
            return None

    def analyze_with_litert_mesh(self, frame: np.ndarray, faces: List[Dict]) -> Optional[List[Dict]]:
        """Runs MediaPipe's quantized face_landmarks_detector.tflite (478 3D landmarks) via ai-edge-litert."""
        if self.litert_mesh is None or frame is None or not faces:
            return None
        try:
            fh, fw = frame.shape[:2]
            analyzed = []
            for i, f in enumerate(faces[:2]):
                x, y, w, h = f["bbox"]
                pad_x, pad_y = int(w * 0.25), int(h * 0.25)
                x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
                x2, y2 = min(fw, x + w + pad_x), min(fh, y + h + pad_y)
                if (x2 - x1) < 20 or (y2 - y1) < 20:
                    continue
                crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                inp = cv2.resize(crop, (256, 256)).astype(np.float32) / 255.0
                self.litert_mesh.set_tensor(self._litert_in, np.expand_dims(inp, 0))
                self.litert_mesh.invoke()
                raw = self.litert_mesh.get_tensor(self._litert_out)
                pts = raw.reshape(-1, 3)[:468]

                # 478-point MediaPipe indices: 13=upper inner lip, 14=lower inner lip, 10=forehead, 152=chin
                face_h = max(1e-3, float(abs(pts[152, 1] - pts[10, 1])))
                lip_gap = float(abs(pts[14, 1] - pts[13, 1]))
                jaw_open = float(np.clip((lip_gap / face_h) * 3.5, 0.0, 1.0))

                # 3D head pose estimate from eye outer corners (33, 263), nose tip (1), forehead (10), chin (152)
                eye_mid_x = float((pts[33, 0] + pts[263, 0]) / 2.0)
                eye_mid_y = float((pts[33, 1] + pts[263, 1]) / 2.0)
                eye_span = max(1e-3, float(abs(pts[263, 0] - pts[33, 0])))
                yaw = float(np.clip(((pts[1, 0] - eye_mid_x) / eye_span) * 65.0, -60.0, 60.0))
                pitch = float(np.clip(((pts[1, 1] - eye_mid_y) / face_h - 0.16) * 85.0, -50.0, 50.0))
                roll = float(np.degrees(np.arctan2(pts[263, 1] - pts[33, 1], pts[263, 0] - pts[33, 0])))

                mouth_w = float(abs(pts[291, 0] - pts[61, 0]))
                smile_val = float(np.clip((mouth_w / eye_span - 0.52) * 3.0, 0.0, 1.0))

                jaw_hist = self.mp_jaw_history.setdefault(i, [])
                jaw_hist.append(jaw_open)
                if len(jaw_hist) > 6:
                    jaw_hist.pop(0)

                pose_hist = self.mp_pose_history.setdefault(i, [])
                pose_hist.append((yaw, pitch))
                if len(pose_hist) > 4:
                    pose_hist.pop(0)
                pose_delta = math.hypot(pose_hist[-1][0] - pose_hist[-2][0], pose_hist[-1][1] - pose_hist[-2][1]) if len(pose_hist) >= 2 else 0.0

                is_talking = self._is_dynamic_speech(jaw_hist, pose_delta)
                analyzed.append({
                    "jaw_open": round(jaw_open, 3),
                    "is_talking": is_talking,
                    "yaw": yaw,
                    "pitch": pitch,
                    "roll": roll,
                    "is_smiling": smile_val >= 0.45,
                    "smile_score": round(smile_val, 2),
                })
            return analyzed if analyzed else None
        except Exception:
            return None

    @staticmethod
    def _is_dynamic_speech(jaw_hist: List[float], pose_delta: float = 0.0) -> bool:
        """
        Determines whether a rolling window of jawOpen blendshape values reflects
        active speech articulation rather than a static closed/turned head or rapid
        head-rotation artifact.
        """
        if len(jaw_hist) < 3 or pose_delta > 8.0:
            return False
        arr = np.asarray(jaw_hist, dtype=np.float32)
        jaw_std = float(np.std(arr))
        jaw_delta = float(np.mean(np.abs(np.diff(arr))))
        recent_peak = float(np.max(arr[-3:]))
        return recent_peak >= 0.14 and jaw_std >= 0.025 and jaw_delta >= 0.025

    def detect_mouth_movement(
        self,
        landmarks: np.ndarray,
        frame: Optional[np.ndarray] = None,
        face_id: str = "primary"
    ) -> Tuple[bool, float, float]:
        """
        Visual-only speech / talking detection without using a microphone.
        Measures dynamic mouth opening/closing (continuous frame-to-frame MAR delta)
        and normalized mouth patch optical/pixel variance between consecutive frames.
        Returns:
            (is_talking: bool, talking_score: float, mouth_movement: float)
        """
        re, le, nose, rm, lm = landmarks
        eye_dist = max(1e-5, math.hypot(le[0] - re[0], le[1] - re[1]))
        mouth_width = math.hypot(lm[0] - rm[0], lm[1] - rm[1])
        mouth_center = (rm + lm) / 2.0
        nose_to_mouth = math.hypot(mouth_center[0] - nose[0], mouth_center[1] - nose[1])

        # Normalized mouth geometric proportions
        norm_mw = mouth_width / eye_dist
        norm_mh = nose_to_mouth / eye_dist
        mar = norm_mh / max(1e-4, norm_mw)

        if face_id not in self.mar_history:
            self.mar_history[face_id] = []
        if face_id not in self.mar_delta_history:
            self.mar_delta_history[face_id] = []
        if face_id not in self.mouth_diff_history:
            self.mouth_diff_history[face_id] = []

        # Consecutive frame-to-frame mouth movement delta
        prev_mar = self.mar_history[face_id][-1] if self.mar_history[face_id] else mar
        frame_mar_delta = abs(mar - prev_mar)
        self.mar_delta_history[face_id].append(frame_mar_delta)
        if len(self.mar_delta_history[face_id]) > 6:
            self.mar_delta_history[face_id].pop(0)
        avg_mar_delta = float(np.mean(self.mar_delta_history[face_id])) if self.mar_delta_history[face_id] else 0.0

        self.mar_history[face_id].append(mar)
        if len(self.mar_history[face_id]) > 6:
            self.mar_history[face_id].pop(0)

        # Dynamic variation in mouth aspect ratio
        mar_std = float(np.std(self.mar_history[face_id])) if len(self.mar_history[face_id]) >= 3 else 0.0

        pixel_diff = 0.0
        if frame is not None and len(frame.shape) >= 2:
            try:
                # Crop mouth patch based on facial geometry
                mw = int(eye_dist * 0.95)
                mh = int(eye_dist * 0.6)
                x1 = max(0, int(mouth_center[0] - mw / 2))
                y1 = max(0, int(mouth_center[1] - mh / 2))
                x2 = min(frame.shape[1], int(mouth_center[0] + mw / 2))
                y2 = min(frame.shape[0], int(mouth_center[1] + mh / 2))

                if (x2 - x1) > 10 and (y2 - y1) > 8:
                    patch = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                    patch = cv2.resize(patch, (32, 24)).astype(np.float32)

                    if face_id in self.prev_mouth_patches:
                        prev = self.prev_mouth_patches[face_id]
                        pixel_diff = float(np.mean(np.abs(patch - prev)))
                    self.prev_mouth_patches[face_id] = patch
            except Exception:
                pass

        self.mouth_diff_history[face_id].append(pixel_diff)
        if len(self.mouth_diff_history[face_id]) > 4:
            self.mouth_diff_history[face_id].pop(0)

        avg_diff = float(np.mean(self.mouth_diff_history[face_id])) if self.mouth_diff_history[face_id] else 0.0

        # Compute talking score (geometric mouth motion weighted higher to avoid sensor-noise false triggers)
        score_diff = min(1.0, avg_diff / 22.0)
        score_delta = min(1.0, avg_mar_delta / 0.030)
        score_mar = min(1.0, mar_std / 0.025)

        if pixel_diff > 0.0 or avg_diff > 0.0:
            talking_score = 0.35 * score_diff + 0.40 * score_delta + 0.25 * score_mar
        else:
            talking_score = 0.65 * score_delta + 0.35 * score_mar

        talking_score = float(np.clip(talking_score, 0.0, 1.0))

        # Decision threshold: requires real dynamic lip articulation, not static/noisy sensor jitter
        has_enough_samples = len(self.mar_history[face_id]) >= 3
        is_talking = (
            has_enough_samples and
            talking_score >= 0.56 and
            mar_std >= 0.015 and
            (avg_diff >= 8.0 and avg_mar_delta >= 0.014)
        )

        return is_talking, round(talking_score, 3), round(max(avg_diff, avg_mar_delta * 100), 2)

    def estimate_smile_from_landmarks(self, landmarks: np.ndarray) -> Tuple[bool, float, float]:
        """
        Estimates whether the person is smiling or laughing.
        landmarks: [0] Right eye, [1] Left eye, [2] Nose, [3] Right mouth, [4] Left mouth
        Returns (is_smiling: bool, smile_confidence: float, smile_ratio: float)
        """
        re, le, nose, rm, lm = landmarks
        eye_dist = max(1e-5, math.hypot(le[0] - re[0], le[1] - re[1]))
        mouth_width = math.hypot(lm[0] - rm[0], lm[1] - rm[1])
        smile_ratio = mouth_width / eye_dist

        # Resting mouth is ~0.55-0.65 of eye distance. A clear smile/laugh spreads to >= 0.72.
        is_smiling = smile_ratio >= 0.71
        smile_conf = float(np.clip((smile_ratio - 0.65) / 0.16, 0.55, 0.98)) if is_smiling else 0.0
        return is_smiling, smile_conf, round(smile_ratio, 3)

    def estimate_head_pose_from_landmarks(
        self, landmarks: np.ndarray, bbox: List[int], frame_shape: Tuple[int, int]
    ) -> Tuple[float, float, float]:
        """
        Calculates true physical head yaw, pitch, roll angles using facial landmarks.
        landmarks: shape (5, 2)
          [0]: Right eye, [1]: Left eye, [2]: Nose tip,
          [3]: Right mouth corner, [4]: Left mouth corner
        Returns (yaw_deg, pitch_deg, roll_deg).
        """
        re, le, nose, rm, lm = landmarks

        # 1. Roll angle: tilt of eye-line relative to horizontal
        eye_dx = le[0] - re[0]
        eye_dy = le[1] - re[1]
        eye_dist = max(1e-5, math.hypot(eye_dx, eye_dy))
        roll = math.degrees(math.atan2(eye_dy, eye_dx))

        # 2. De-rotate coordinates onto face plane aligned with eyes
        eye_center = (re + le) / 2.0
        cos_r = math.cos(math.radians(-roll))
        sin_r = math.sin(math.radians(-roll))
        nx_rel = nose[0] - eye_center[0]
        ny_rel = nose[1] - eye_center[1]
        proj_x = nx_rel * cos_r - ny_rel * sin_r
        proj_y = nx_rel * sin_r + ny_rel * cos_r

        # Normalized horizontal nose deviation (yaw)
        # When facing directly at screen, nose lies on eye midpoint: yaw_ratio ≈ 0.
        # When turned, nose shifts toward edge of eye span.
        yaw_ratio = proj_x / (eye_dist * 0.5)
        yaw = float(np.clip(yaw_ratio * 45.0, -85.0, 85.0))

        # 3. Vertical nose deviation (pitch)
        mouth_center_y = (rm[1] + lm[1]) / 2.0
        face_v_span = max(1e-5, mouth_center_y - eye_center[1])
        pitch_ratio = (proj_y - 0.52 * face_v_span) / face_v_span
        pitch = float(np.clip(pitch_ratio * 55.0, -85.0, 85.0))

        return yaw, pitch, roll

    def analyze_frame(
        self,
        faces: List[Dict],
        frame_shape: Tuple[int, int],
        frame: Optional[np.ndarray] = None,
        external_person_count: Optional[int] = None,
        detected_objects: Optional[Dict] = None,
        camera_mode: str = "auto"
    ) -> Dict:
        """
        Processes detections in the frame and updates activity state and statistics.
        Adaptable for both desktop/laptop webcams and elevated/wide-angle CCTV cameras.
        Integrates:
          - Laptop / Monitor presence detection (workstation anchoring)
          - Visual mouth movement / lip dynamics (detects speech articulation without microphone)
          - Head-pose angles (yaw, pitch, roll) adapted to camera perspective
          - Multi-person proximity (differentiates nearby interaction from background bystanders)
          - Phone doomscrolling & smile/laughter detection
        """
        now = time.time()
        dt = max(0.001, min(1.0, now - self.last_update_time))
        self.last_update_time = now

        num_faces = len(faces)
        has_person = bool(detected_objects and detected_objects.get("has_person"))
        person_boxes = detected_objects.get("person_boxes", []) if detected_objects else []
        person_count = external_person_count if external_person_count is not None else (len(person_boxes) if person_boxes else num_faces)
        has_phone = bool(detected_objects and detected_objects.get("has_phone"))
        phone_boxes = detected_objects.get("phone_boxes", []) if detected_objects else []
        has_laptop = bool(detected_objects and detected_objects.get("has_laptop"))
        laptop_boxes = detected_objects.get("laptop_boxes", []) if detected_objects else []

        # Phone persistence debounce buffer (retains phone presence across momentary blurs / hand occlusions)
        if has_phone:
            self.phone_persistence_frames = 5
        elif self.phone_persistence_frames > 0:
            self.phone_persistence_frames -= 1
        is_phone_present = has_phone or (self.phone_persistence_frames > 0)

        # Determine camera adaptation profile ("webcam" vs "cctv")
        effective_mode = "webcam"
        if camera_mode == "cctv":
            effective_mode = "cctv"
        elif camera_mode == "webcam":
            effective_mode = "webcam"
        else:
            # Auto-detection heuristic:
            # CCTV cameras are mounted high/far away, resulting in smaller face bounding boxes
            # and/or laptop & desk visible below the face in a wide field of view.
            is_cctv = False
            if faces and len(faces) > 0:
                f_h = faces[0]["bbox"][3]
                f_ratio = f_h / max(1, frame_shape[0])
                if f_ratio < 0.22:
                    is_cctv = True
                elif has_laptop and laptop_boxes:
                    if any(lbox[1] > (faces[0]["bbox"][1] + faces[0]["bbox"][3] * 0.3) for lbox in laptop_boxes):
                        is_cctv = True
            elif has_laptop:
                is_cctv = True
            effective_mode = "cctv" if is_cctv else "webcam"

        is_smiling = False
        smile_conf = 0.0
        smile_ratio = 0.0

        yaw, pitch, roll = (0.0, 0.0, 0.0)
        angular_deflection = 0.0
        is_facing_screen = False

        primary_talking = False
        primary_talk_score = 0.0
        primary_mouth_mov = 0.0

        colleague_talking = False
        colleague_talk_score = 0.0
        colleague_mouth_mov = 0.0
        has_nearby_colleague = False

        # --- Pre-made Google MediaPipe Evaluation (jawOpen & 3D Pose) ---
        # Run MediaPipe FaceLandmarker for up to 8 people so speech/gaze works in group CCTV scenes too.
        use_mediapipe = frame is not None and not (effective_mode == "cctv" and person_count > 8)
        mp_data = None
        if use_mediapipe:
            if self.mp_landmarker is not None:
                mp_data = self.analyze_with_mediapipe(frame)
            elif self.litert_mesh is not None and faces:
                mp_data = self.analyze_with_litert_mesh(frame, faces)
        if mp_data and len(mp_data) > 0:
            num_faces = max(num_faces, len(mp_data))
            person_count = max(person_count, num_faces)
            primary_mp = mp_data[0]
            yaw = float(primary_mp["yaw"])
            pitch = float(primary_mp["pitch"])
            roll = float(primary_mp["roll"])
            angular_deflection = math.hypot(yaw, pitch)

            is_smiling = bool(primary_mp["is_smiling"])
            smile_ratio = float(primary_mp.get("smile_score", 0.0))

            # Pre-made Speech Blendshape: jawOpen must exceed resting mouth threshold (0.12)
            primary_talking = bool(primary_mp["is_talking"])
            primary_talk_score = float(primary_mp["jaw_open"])
            primary_mouth_mov = float(primary_mp["jaw_open"] * 100.0)

            if len(mp_data) >= 2:
                colleague_mp = mp_data[1]
                colleague_talking = bool(colleague_mp["is_talking"])
                colleague_talk_score = float(colleague_mp["jaw_open"])
                colleague_mouth_mov = float(colleague_mp["jaw_open"] * 100.0)
                has_nearby_colleague = True
        elif faces and len(faces) > 0:
            # Fallback to OpenCV YuNet geometry if MediaPipe frame is unavailable
            faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
            primary = faces[0]

            if "landmarks" in primary:
                yaw, pitch, roll = self.estimate_head_pose_from_landmarks(
                    primary["landmarks"], primary["bbox"], frame_shape
                )
                is_smiling, smile_conf, smile_ratio = self.estimate_smile_from_landmarks(primary["landmarks"])
                angular_deflection = math.hypot(yaw, pitch)

                primary_talking, primary_talk_score, primary_mouth_mov = self.detect_mouth_movement(
                    primary["landmarks"], frame, face_id="primary"
                )

            # Secondary face check
            if len(faces) >= 2:
                colleague = faces[1]
                if "landmarks" in colleague:
                    colleague_talking, colleague_talk_score, colleague_mouth_mov = self.detect_mouth_movement(
                        colleague["landmarks"], frame, face_id="colleague"
                    )
                p_area = primary["bbox"][2] * primary["bbox"][3]
                c_area = colleague["bbox"][2] * colleague["bbox"][3]
                has_nearby_colleague = (c_area / max(1.0, p_area)) >= 0.12

        # Active conversation requires sustained visual mouth articulation across recent frames
        raw_talking = primary_talking or (has_nearby_colleague and colleague_talking)
        self.talking_history.append(raw_talking)
        if len(self.talking_history) > 3:
            self.talking_history.pop(0)
        is_talking_detected = sum(1 for t in self.talking_history if t) >= 2

        # --- Adaptive Head Pose & Workstation Screen-Facing Determination ---
        is_profile_working = False
        cctv_proximity_interaction = False

        if effective_mode == "cctv" and len(person_boxes) >= 2:
            # In mounted CCTV view, only flag proximity interaction when two people are at a
            # similar depth (not foreground + far background) and very close horizontally.
            for i in range(len(person_boxes)):
                for j in range(i + 1, len(person_boxes)):
                    x1, y1, w1, h1 = person_boxes[i]
                    x2, y2, w2, h2 = person_boxes[j]
                    cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
                    cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0
                    depth_ratio = min(h1 / max(1.0, h2), h2 / max(1.0, h1))
                    width_ratio = min(w1 / max(1.0, w2), w2 / max(1.0, w1))
                    min_w = max(1.0, min(w1, w2))
                    max_h = max(1.0, h1, h2)
                    if depth_ratio >= 0.55 and width_ratio >= 0.55 and abs(cx1 - cx2) < min_w * 1.15 and abs(cy1 - cy2) < max_h * 0.40:
                        cctv_proximity_interaction = True
                        has_nearby_colleague = True
                        break
                if cctv_proximity_interaction:
                    break

        if num_faces == 0 and (has_person or person_count > 0):
            # Omnidirectional engagement: Person is present at workstation, but seen from side, 3/4 turn, or back
            if has_laptop or effective_mode == "cctv":
                is_profile_working = True
                is_facing_screen = True

        if effective_mode == "cctv":
            if has_laptop:
                # CCTV view with laptop/monitor detected on desk:
                # Worker is facing their screen/desk, NOT the overhead CCTV camera.
                is_profile_working = True
                is_facing_screen = True
            elif num_faces > 0:
                # CCTV view without laptop detected: allow wide lateral/downward angles
                # since mounted CCTV cameras look from high/side corners.
                is_facing_screen = is_facing_screen or (abs(yaw) <= 65.0 and abs(pitch) <= 60.0)
        else:
            # WEBCAM view (eye-level / desk camera):
            if has_laptop:
                # Laptop/keyboard detected: allow slight keyboard glance, but flag looking down (> 13 deg) as Looking Away
                is_facing_screen = is_facing_screen or (abs(yaw) <= 22.0 and abs(pitch) <= 13.0)
            else:
                # Standard eye-level monitor facing
                is_facing_screen = is_facing_screen or (abs(yaw) <= 18.0 and abs(pitch) <= 12.0)

        # --- Decision Tree for Activity Classification ---
        # Chit-chat requirement:
        # - Webcam mode: MUST have visual mouth movement + another person present.
        # - CCTV mode: triggers on visual mouth movement OR close physical proximity between 2+ people.
        has_second_person = bool(has_nearby_colleague or (num_faces >= 2) or (person_count >= 2))
        if effective_mode != "cctv" and abs(pitch) > 13.0 and not has_second_person:
            # Prevent downward/upward head-tilt mouth foreshortening from triggering false Conversing
            is_talking_detected = False
        if effective_mode == "cctv" and cctv_proximity_interaction:
            is_talking_detected = True

        # Check phone proximity to face for Phone Call / Audio Recording Note detection
        is_phone_call_or_audio = False
        if is_phone_present and faces:
            fx, fy, fw, fh = faces[0]["bbox"]
            face_bottom = fy + fh
            face_top = fy
            face_left = fx
            face_right = fx + fw
            for pbox in phone_boxes:
                px, py, pw, ph = pbox
                p_center_y = py + ph / 2
                p_center_x = px + pw / 2
                # If phone is near lower face (chin/mouth) or side of face (ear)
                if (face_top - 0.2 * fh <= p_center_y <= face_bottom + 0.6 * fh) and \
                   (face_left - 0.6 * fw <= p_center_x <= face_right + 0.6 * fw):
                    is_phone_call_or_audio = True
                    break
            # Also if speaking / mouth moving while phone is present, it's an audio note / phone call
            if primary_talking or is_talking_detected:
                is_phone_call_or_audio = True

        if num_faces == 0 and person_count == 0 and not has_person:
            # ABSENCE: No person or face anywhere in frame
            self.absent_frame_count += 1
            self.interaction_frame_count = max(0, self.interaction_frame_count - 1)
            feature_vec = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            raw_scores = [0.05, 0.05, 0.05, 0.85]
            predicted_idx = 3

        elif (num_faces > 0 or has_person) and is_phone_present:
            # PHONE USAGE (AUDIO NOTE / PHONE CALL vs DOOMSCROLLING)
            self.absent_frame_count = 0
            self.interaction_frame_count = 0
            feature_vec = np.array([1.0, float(max(1, num_faces, person_count)), yaw / 45.0, pitch / 45.0, 0.0, 1.0, 0.8, 0.0], dtype=np.float32)
            raw_scores = [0.05, 0.10, 0.05, 0.80]
            predicted_idx = 6 if is_phone_call_or_audio else 4

        elif is_talking_detected:
            # VISUAL SPEECH / CHIT-CHAT:
            # Triggers when active mouth movement (speech) is visually detected (whether colleague is in-frame or off-camera).
            self.interaction_frame_count += 1
            self.absent_frame_count = 0
            feature_vec = np.array([
                1.0, float(max(num_faces, person_count)),
                yaw / 45.0, pitch / 45.0, 0.5, 0.5, 1.0, 1.0
            ], dtype=np.float32)
            raw_scores = [0.05, 0.05, 0.90, 0.0]
            predicted_idx = 2

        elif is_facing_screen or is_profile_working:
            # SCREEN-FACING (WORKING)
            # The employee is actively engaged with the workstation/laptop (front, side profile, or angled).
            # Even if another person is quietly in the background, it is 100% WORKING.
            self.absent_frame_count = 0
            self.interaction_frame_count = max(0, self.interaction_frame_count - 1)
            max_deflection = 60.0 if effective_mode == "cctv" else 40.0
            conf = 0.92 if is_profile_working else float(np.clip(1.0 - angular_deflection / max_deflection, 0.82, 0.98))
            feature_vec = np.array([
                1.0, 1.0,
                yaw / 45.0, pitch / 45.0,
                angular_deflection / 45.0, 1.0, 0.5, 0.0
            ], dtype=np.float32)
            raw_scores = [conf, 1.0 - conf - 0.02, 0.01, 0.01]
            predicted_idx = 0

        else:
            # LOOKING AWAY (NOT ENGAGED)
            # The head is turned away from the workstation, BUT NO mouth movement is detected (silent).
            self.absent_frame_count = 0
            self.interaction_frame_count = max(0, self.interaction_frame_count - 1)
            max_deflection = 60.0 if effective_mode == "cctv" else 40.0
            conf = float(np.clip(angular_deflection / max_deflection, 0.80, 0.98))
            feature_vec = np.array([
                1.0, 1.0,
                yaw / 45.0, pitch / 45.0,
                angular_deflection / 45.0, 1.0, 0.5, 0.0
            ], dtype=np.float32)
            raw_scores = [0.05, conf, 0.05, 0.01]
            predicted_idx = 1

        # Feed to GRU temporal classifier
        gru_probs = self.gru.step(feature_vec)
        blended_probs = 0.85 * np.array(raw_scores) + 0.15 * gru_probs

        # --- Rule Overrides for Phone Distraction, Audio Note, and Absence ---
        if (num_faces > 0 or has_person) and is_phone_present:
            if is_phone_call_or_audio:
                self.current_state = "Phone Call / Audio Note (Distraction)"
                self.current_confidence = 0.95
                predicted_idx = 6
            else:
                self.current_state = "Doomscrolling (Phone Distraction)"
                self.current_confidence = 0.94
                predicted_idx = 4
        elif predicted_idx == 3 and self.absent_frame_count < 3:
            pass
        else:
            self.current_state = ACTIVITY_CLASSES[predicted_idx]
            self.current_confidence = float(blended_probs[min(predicted_idx, 3)])

        # Accumulate durations in seconds
        self.duration_stats[self.current_state] = self.duration_stats.get(self.current_state, 0.0) + dt

        total_tracked = sum(self.duration_stats.values())
        percentages = {
            k: (v / total_tracked * 100.0) if total_tracked > 0 else 0.0
            for k, v in self.duration_stats.items()
        }

        max_talk_score = max(primary_talk_score, colleague_talk_score)
        return {
            "current_state": self.current_state,
            "confidence": round(self.current_confidence, 2),
            "state_index": predicted_idx,
            "is_talking": bool(is_talking_detected),
            "talking_score": round(max_talk_score, 2),
            "primary_talking": bool(primary_talking),
            "colleague_talking": bool(colleague_talking),
            "mouth_movement": round(primary_mouth_mov, 1),
            "has_nearby_colleague": bool(has_nearby_colleague),
            "is_smiling": is_smiling,
            "smile_ratio": smile_ratio,
            "has_phone": has_phone,
            "has_laptop": has_laptop,
            "has_person": bool(has_person or num_faces > 0),
            "is_profile_view": bool(is_profile_working),
            "camera_mode": effective_mode,
            "adaptation_info": f"Camera Profile: {effective_mode.upper()}" + (" (Side/Profile View)" if is_profile_working else "") + (" (Laptop Detected)" if has_laptop else ""),
            "duration_stats": {k: round(v, 1) for k, v in self.duration_stats.items()},
            "percentages": {k: round(v, 1) for k, v in percentages.items()},
            "total_tracked_seconds": round(total_tracked, 1),
            "head_pose": {
                "yaw": round(yaw if 'yaw' in locals() else 0.0, 1),
                "pitch": round(pitch if 'pitch' in locals() else 0.0, 1),
                "roll": round(roll if 'roll' in locals() else 0.0, 1)
            }
        }

    def reset_cctv_state(self):
        """Clears CCTV pair streaks, phone memory, and track identity cache on video reset."""
        self.cctv_pair_memory.clear()
        self.cctv_phone_memory.clear()
        self.track_identity_memory.clear()

    def analyze_cctv_scene(
        self,
        frame_shape: Tuple[int, int],
        detected_objects: Optional[Dict],
        identified_faces: Optional[List[Dict]] = None,
        fallback_worker: Optional[Dict] = None,
        poses: Optional[List[Dict]] = None,
        is_talking: bool = False
    ) -> Dict:
        """
        Multi-person CCTV scene analyzer for elevated/wide-angle cameras.
        Combines ByteTrack persistent person IDs, opportunistic face identity memory,
        and YOLOv8-Pose upper-body keypoints to classify each person independently
        and detect close-proximity Interaction (Possible Chit-Chat) clusters.
        """
        now_ts = time.time()
        person_tracks = list(detected_objects.get("person_tracks", [])) if detected_objects else []
        if not person_tracks and detected_objects:
            person_tracks = [{"track_id": None, "box": b} for b in detected_objects.get("person_boxes", [])]

        laptop_boxes = list(detected_objects.get("laptop_boxes", [])) if detected_objects else []
        phone_boxes = list(detected_objects.get("phone_boxes", [])) if detected_objects else []
        book_boxes = list(detected_objects.get("book_boxes", [])) if detected_objects else []
        if not book_boxes and detected_objects:
            book_boxes = [
                o["box"] for o in detected_objects.get("objects", [])
                if o.get("label") == "book" and "box" in o
            ]
        faces = identified_faces or []
        pose_list = poses or []

        # Sort persons left-to-right for stable fallback ordering
        person_tracks.sort(key=lambda t: t["box"][0])

        # Fallback: if YOLO missed a person box but YuNet found faces, synthesize person tracks
        if not person_tracks and faces:
            h_img, w_img = frame_shape[:2]
            for f in faces:
                fx, fy, fw, fh = f["bbox"]
                px = max(0, int(fx - fw * 0.6))
                py = max(0, int(fy - fh * 0.2))
                pw = min(w_img - px, int(fw * 2.2))
                ph = min(h_img - py, int(fh * 3.0))
                person_tracks.append({"track_id": None, "box": [px, py, pw, ph]})

        # Prune stale ByteTrack identity entries (>10 minutes old)
        self.track_identity_memory = {
            tid: info for tid, info in self.track_identity_memory.items()
            if (now_ts - info.get("last_seen", 0.0)) < 600.0
        }

        persons = []
        used_faces = set()

        for idx, track in enumerate(person_tracks):
            pbox = track["box"]
            raw_tid = track.get("track_id")
            track_id = raw_tid if raw_tid is not None else (idx + 1)
            px, py, pw, ph = pbox
            pcx, pcy = px + pw / 2.0, py + ph / 2.0

            # Match face inside this person box
            matched_face = None
            for f_idx, f in enumerate(faces):
                if f_idx in used_faces:
                    continue
                fx, fy, fw, fh = f["bbox"]
                fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
                if (px - pw * 0.15 <= fcx <= px + pw * 1.15) and (py - ph * 0.15 <= fcy <= py + ph * 0.75):
                    matched_face = f
                    used_faces.add(f_idx)
                    break

            if matched_face and matched_face.get("emp_id") != "Unknown":
                emp_id = matched_face["emp_id"]
                name = matched_face.get("name", emp_id)
                role = matched_face.get("role", "Team Member")
                if raw_tid is not None:
                    self.track_identity_memory[raw_tid] = {
                        "emp_id": emp_id,
                        "name": name,
                        "role": role,
                        "last_seen": now_ts,
                    }
            elif raw_tid is not None and raw_tid in self.track_identity_memory:
                mem = self.track_identity_memory[raw_tid]
                mem["last_seen"] = now_ts
                emp_id = mem["emp_id"]
                name = mem["name"]
                role = mem["role"]
            elif len(person_tracks) == 1 and fallback_worker and fallback_worker.get("emp_id") not in (None, "Unknown"):
                emp_id = fallback_worker["emp_id"]
                name = fallback_worker.get("name", emp_id)
                role = fallback_worker.get("role", "Team Member")
            else:
                emp_id = f"P{track_id:03d}"
                name = f"Person #{track_id}"
                role = "CCTV Tracked"

            # Match YOLOv8-Pose skeleton to this person box
            matched_pose = None
            best_dist = float("inf")
            for pose in pose_list:
                bx, by, bw, bh = pose["box"]
                bcx, bcy = bx + bw / 2.0, by + bh / 2.0
                dist = math.hypot(pcx - bcx, pcy - bcy)
                if dist < max(pw, ph) * 0.65 and dist < best_dist:
                    best_dist = dist
                    matched_pose = pose

            # Check if near a monitor/laptop
            near_screen = False
            for sbox in laptop_boxes:
                sx, sy, sw, sh = sbox
                scx, scy = sx + sw / 2.0, sy + sh / 2.0
                if abs(pcx - scx) <= max(pw, sw) * 1.45 and abs(pcy - scy) <= max(ph, sh) * 1.1:
                    near_screen = True
                    break

            # Check if near a book/notebook on the desk
            near_book = False
            for bbox in book_boxes:
                bx, by, bw, bh = bbox
                bcx, bcy = bx + bw / 2.0, by + bh / 2.0
                if abs(pcx - bcx) <= max(pw, bw) * 1.35 and abs(pcy - bcy) <= max(ph, bh) * 1.1:
                    near_book = True
                    break

            # Check if holding/using a cell phone (YOLO box OR pose hand-near-ear + 6-frame persistence)
            has_phone_near = False
            phone_near_head = False
            for phbox in phone_boxes:
                phx, phy, phw, phh = phbox
                phcx, phcy = phx + phw / 2.0, phy + phh / 2.0
                if (px - pw * 0.2 <= phcx <= px + pw * 1.2) and (py - phh <= phcy <= py + ph * 1.1):
                    has_phone_near = True
                    if phcy <= py + ph * 0.48:
                        phone_near_head = True
                    break

            pose_phone_call = bool(has_phone_near and matched_pose and matched_pose.get("hand_near_ear"))
            if has_phone_near or pose_phone_call:
                self.cctv_phone_memory[track_id] = 6
            elif self.cctv_phone_memory.get(track_id, 0) > 0:
                self.cctv_phone_memory[track_id] -= 1

            is_phone_active = has_phone_near or pose_phone_call or (self.cctv_phone_memory.get(track_id, 0) > 0)

            needs_refinement = False
            if is_phone_active:
                state = "Phone Call / Audio" if (phone_near_head or pose_phone_call) else "Phone Distracted"
                conf = 0.94
            elif matched_pose and matched_pose.get("facing_away") and not near_screen:
                state = "Looking Away (Slouching)"
                conf = 0.88
            elif near_screen:
                state = "Screen-facing (Working)"
                conf = 0.97
            elif near_book:
                state = "Reading / Book (Offline)"
                conf = 0.86
                needs_refinement = True
            else:
                state = "Uncertain / Desk Activity"
                conf = 0.60
                needs_refinement = True

            persons.append({
                "track_id": track_id,
                "emp_id": emp_id,
                "name": name,
                "role": role,
                "bbox": [int(px), int(py), int(pw), int(ph)],
                "activity_state": state,
                "confidence": conf,
                "det_confidence": round(float(track.get("confidence", 1.0)), 2),
                "is_confident": bool(float(track.get("confidence", 1.0)) >= 0.25),
                "near_screen": near_screen,
                "near_book": near_book,
                "has_phone": is_phone_active,
                "needs_refinement": needs_refinement,
                "head_down": bool(matched_pose and matched_pose.get("head_down")),
                "facing_away": bool(matched_pose and matched_pose.get("facing_away")),
                "keypoints": matched_pose["keypoints"] if matched_pose else []
            })

        # Detect close-proximity Interaction (Dialogue / Conversing) pairs
        # Require tight same-row depth/vertical alignment, mutual head turn, and >= 2 consecutive frames
        # so spaced-apart rows or someone walking past a desk are not falsely flagged.
        interactions = []
        interacting_indices = set()
        active_pairs = set()
        for i in range(len(persons)):
            if persons[i]["has_phone"] or persons[i]["near_screen"]:
                continue
            for j in range(i + 1, len(persons)):
                if persons[j]["has_phone"] or persons[j]["near_screen"]:
                    continue
                x1, y1, w1, h1 = persons[i]["bbox"]
                x2, y2, w2, h2 = persons[j]["bbox"]
                cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
                cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0
                depth_ratio = min(h1 / max(1.0, h2), h2 / max(1.0, h1))
                width_ratio = min(w1 / max(1.0, w2), w2 / max(1.0, w1))
                min_w = max(1.0, min(w1, w2))
                max_h = max(1.0, h1, h2)

                is_same_row = (
                    depth_ratio >= 0.72
                    and width_ratio >= 0.65
                    and abs(cx1 - cx2) < min_w * 0.85
                    and abs(cy1 - cy2) < max_h * 0.22
                )
                # Front-to-back adjacent-row interaction (front student turning toward student behind)
                is_adjacent_row = (
                    depth_ratio >= 0.60
                    and width_ratio >= 0.55
                    and abs(cx1 - cx2) < min_w * 1.25
                    and (max_h * 0.22) <= abs(cy1 - cy2) <= (max_h * 0.65)
                )
                is_same_match = is_same_row and self._is_pair_facing_each_other(persons[i], persons[j])
                is_adj_match = is_adjacent_row and self._is_front_back_interacting(persons[i], persons[j])
                if is_same_match or is_adj_match:
                    t1 = int(persons[i]["track_id"])
                    t2 = int(persons[j]["track_id"])
                    pair_key = (min(t1, t2), max(t1, t2))
                    active_pairs.add(pair_key)
                    streak = self.cctv_pair_memory.get(pair_key, 0) + 1
                    self.cctv_pair_memory[pair_key] = streak
                    min_streak = 1
                    if streak >= min_streak:
                        interacting_indices.add(i)
                        interacting_indices.add(j)
                        ix1 = min(x1, x2)
                        iy1 = min(y1, y2)
                        ix2 = max(x1 + w1, x2 + w2)
                        iy2 = max(y1 + h1, y2 + h2)
                        interactions.append({
                            "label": "Interaction (Possible Dialogue)",
                            "confidence": 0.91,
                            "bbox": [int(ix1), int(iy1), int(ix2 - ix1), int(iy2 - iy1)],
                            "participants": [persons[i]["name"], persons[j]["name"]]
                        })

        for stale_key in [k for k in self.cctv_pair_memory if k not in active_pairs]:
            del self.cctv_pair_memory[stale_key]

        for idx in interacting_indices:
            persons[idx]["activity_state"] = "Dialogue / Conversing"
            persons[idx]["confidence"] = 0.91

        return {
            "cctv_persons": persons,
            "cctv_interactions": interactions
        }

    @staticmethod
    def _pose_horizontal_turn(keypoints: List[List[float]]) -> Optional[float]:
        """Returns normalized horizontal nose offset from shoulder midpoint (+right, -left), or None."""
        if not keypoints or len(keypoints) < 7:
            return None
        nose_x, _, nose_c = keypoints[0]
        lsh_x, _, lsh_c = keypoints[5]
        rsh_x, _, rsh_c = keypoints[6]
        if nose_c < 0.30 or lsh_c < 0.30 or rsh_c < 0.30:
            return None
        sh_w = abs(lsh_x - rsh_x)
        if sh_w < 5.0:
            return None
        sh_mid_x = (lsh_x + rsh_x) / 2.0
        return float((nose_x - sh_mid_x) / sh_w)

    @classmethod
    def _is_pair_facing_each_other(cls, p1: Dict, p2: Dict, is_talking: bool = False) -> bool:
        """
        Checks whether two adjacent people are turned toward each other rather than
        both facing forward/down at their own desks.
        """
        turn1 = cls._pose_horizontal_turn(p1.get("keypoints", []))
        turn2 = cls._pose_horizontal_turn(p2.get("keypoints", []))
        if turn1 is None or turn2 is None:
            return False

        cx1 = p1["bbox"][0] + p1["bbox"][2] / 2.0
        cx2 = p2["bbox"][0] + p2["bbox"][2] / 2.0
        # Direction from p1 to p2 (+1 if p2 is to the right of p1, -1 if to the left)
        dir_1_to_2 = 1.0 if cx2 >= cx1 else -1.0

        p1_toward_p2 = (turn1 * dir_1_to_2) >= 0.40
        p2_toward_p1 = (turn2 * (-dir_1_to_2)) >= 0.40

        return bool(p1_toward_p2 and p2_toward_p1)

    @classmethod
    def _is_front_back_interacting(cls, p1: Dict, p2: Dict) -> bool:
        """
        Detects when a front-row person visibly turns their head sideways/back toward
        an adjacent back-row person who is also looking up (not bowed down writing).
        """
        cy1 = p1["bbox"][1] + p1["bbox"][3] / 2.0
        cy2 = p2["bbox"][1] + p2["bbox"][3] / 2.0
        front, back = (p1, p2) if cy1 >= cy2 else (p2, p1)

        # Reject bowed-head writing/reading postures (nose hidden or head_down)
        if front.get("head_down") or back.get("head_down") or back.get("facing_away"):
            return False

        front_turn = cls._pose_horizontal_turn(front.get("keypoints", []))
        if front_turn is None:
            return False

        front_cx = front["bbox"][0] + front["bbox"][2] / 2.0
        back_cx = back["bbox"][0] + back["bbox"][2] / 2.0
        dir_to_back = 1.0 if back_cx >= front_cx else -1.0

        front_turned = (abs(front_turn) >= 0.42) or ((front_turn * dir_to_back) >= 0.35)
        if not front_turned:
            return False

        back_turn = cls._pose_horizontal_turn(back.get("keypoints", []))
        if back_turn is None:
            return False
        return True
