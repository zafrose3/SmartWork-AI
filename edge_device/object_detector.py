"""
SmartWork AI - Object Detector (Phone / Laptop / Workstation Objects)
Uses lightweight YOLO to detect smartphones (doomscrolling) and laptops/monitors.
"""

import os
import platform
import cv2
import numpy as np
from typing import Dict, List

# Target COCO class indices for workplace activity (Omnidirectional Person & Equipment)
TARGET_CLASSES = {
    0: "person",         # Detects human body from any angle (front, profile/side, back)
    67: "cell phone",
    63: "laptop",
    62: "monitor",       # tv in COCO, used for workstation screens
    66: "keyboard",
    64: "mouse",
    73: "book"
}

class WorkstationObjectDetector:
    def __init__(self, model_path: str = "models/yolov8n.pt", pose_model_path: str = "models/yolov8n-pose.pt"):
        self.model_path = model_path
        self.pose_model_path = pose_model_path
        self.model = None
        self._pt_model = None
        self.pose_model = None
        self._cctv_tracker_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bytetrack_cctv.yaml")
        self._init_model()

    @staticmethod
    def _prefer_ncnn() -> bool:
        """Uses NCNN (640px) on ARM/Raspberry Pi for fast edge inference unless CCTV_USE_PT=1."""
        if os.getenv("CCTV_USE_NCNN", "").strip() == "1":
            return True
        if os.getenv("CCTV_USE_PT", "").strip() == "1":
            return False
        return platform.machine().lower() in ("aarch64", "arm64", "armv7l", "armv6l")

    def _get_pt_model(self):
        """Lazily loads the PyTorch YOLOv8n model so dense CCTV mode can run at imgsz=960 (NCNN is fixed at 640)."""
        if self._pt_model is not None:
            return self._pt_model
        try:
            from ultralytics import YOLO
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            for candidate in (self.model_path, os.path.join(base_dir, "models", "yolov8n.pt")):
                if candidate and os.path.exists(candidate):
                    self._pt_model = YOLO(candidate)
                    return self._pt_model
        except Exception as e:
            print(f"[OBJECT DETECTOR] PT model fallback unavailable: {e}")
        return None

    def _init_model(self):
        try:
            from ultralytics import YOLO
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            ncnn_path = os.path.join(base_dir, "models", "yolov8n_ncnn_model")
            resolved_path = os.path.join(base_dir, "models", "yolov8n.pt")
            if os.path.exists(ncnn_path):
                self.model = YOLO(ncnn_path, task="detect")
                print(f"[OBJECT DETECTOR] YOLOv8n NCNN initialized from {ncnn_path}.")
            elif os.path.exists(self.model_path):
                self.model = YOLO(self.model_path)
                print("[OBJECT DETECTOR] YOLOv8n initialized successfully.")
            elif os.path.exists(resolved_path):
                self.model = YOLO(resolved_path)
                print("[OBJECT DETECTOR] YOLOv8n initialized successfully.")
            else:
                self.model = YOLO("yolov8n.pt")
                print("[OBJECT DETECTOR] YOLOv8n initialized successfully.")

            ncnn_pose_path = os.path.join(base_dir, "models", "yolov8n-pose_ncnn_model")
            resolved_pose = os.path.join(base_dir, "models", "yolov8n-pose.pt")
            if os.path.exists(ncnn_pose_path):
                self.pose_model = YOLO(ncnn_pose_path, task="pose")
                print(f"[OBJECT DETECTOR] YOLOv8n-Pose NCNN initialized from {ncnn_pose_path}.")
            elif os.path.exists(self.pose_model_path):
                self.pose_model = YOLO(self.pose_model_path)
                print("[OBJECT DETECTOR] YOLOv8n-Pose initialized successfully.")
            elif os.path.exists(resolved_pose):
                self.pose_model = YOLO(resolved_pose)
                print("[OBJECT DETECTOR] YOLOv8n-Pose initialized successfully.")
        except Exception as e:
            print(f"[OBJECT DETECTOR] Warning: YOLO initialization deferred: {e}")
            self.model = None

    def reset_tracker(self):
        """Resets ByteTrack state so replaying or switching videos starts with fresh track IDs."""
        for m in (self.model, self._pt_model):
            if m is not None and hasattr(m, "predictor"):
                m.predictor = None

    def detect(self, frame: np.ndarray, conf_threshold: float = 0.25, cctv_mode: bool = False) -> Dict:
        """
        Runs object detection on frame and returns detected persons (any side/angle),
        phones, laptops, and monitors.
        """
        if self.model is None:
            self._init_model()
            if self.model is None:
                return {
                    "has_person": False,
                    "has_phone": False,
                    "has_laptop": False,
                    "person_boxes": [],
                    "laptop_boxes": [],
                    "phone_boxes": [],
                    "objects": []
                }

        try:
            # In dense CCTV mode, use PT at 960px + lower ByteTrack thresholds so distant seated people are tracked
            active_model = self.model
            imgsz = 320 if self._prefer_ncnn() else 640
            tracker_cfg = "bytetrack.yaml"
            person_min_conf = conf_threshold

            if cctv_mode:
                if not self._prefer_ncnn():
                    pt_model = self._get_pt_model()
                    if pt_model is not None:
                        active_model = pt_model
                        imgsz = 960
                else:
                    imgsz = int(os.getenv("EDGE_CCTV_IMGSZ", "320"))
                if os.path.exists(self._cctv_tracker_path):
                    tracker_cfg = self._cctv_tracker_path
                person_min_conf = min(conf_threshold, 0.12)
                inference_conf = min(0.08, person_min_conf)
            else:
                # Run direct prediction on BGR frame at 640px so low-confidence handheld cell phones are captured
                inference_conf = min(0.09, conf_threshold)

            if cctv_mode:
                try:
                    results = active_model.track(
                        source=frame,
                        persist=True,
                        tracker=tracker_cfg,
                        imgsz=imgsz,
                        conf=inference_conf,
                        verbose=False
                    )
                except Exception:
                    results = active_model.predict(source=frame, imgsz=imgsz, conf=inference_conf, verbose=False)
            else:
                # Workstation mode uses direct predict() so ByteTrack's new_track_thresh (0.25)
                # doesn't drop low-confidence (0.12-0.24) handheld phones between worker intervals.
                results = active_model.predict(source=frame, imgsz=imgsz, conf=inference_conf, verbose=False)
            
            detected_objects = []
            person_boxes = []
            person_tracks = []
            laptop_boxes = []
            phone_boxes = []
            book_boxes = []
            has_person = False
            has_phone = False
            has_laptop = False
            has_book = False

            if results and len(results) > 0:
                boxes = results[0].boxes
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    xyxy = box.xyxy[0].tolist()
                    track_id = int(box.id[0].item()) if getattr(box, "id", None) is not None else None

                    if cls_id in TARGET_CLASSES:
                        label = TARGET_CLASSES[cls_id]
                        # Use 0.12 for cell phone, 0.60 for laptop/monitor/keyboard (avoids printed box false positives),
                        # and standard conf_threshold (0.25) for person.
                        if label == "cell phone":
                            min_conf = 0.35 if cctv_mode else 0.09
                        elif label == "book":
                            min_conf = 0.20
                        elif label in ("laptop", "monitor", "keyboard"):
                            min_conf = 0.60
                        elif label == "person":
                            min_conf = person_min_conf
                        else:
                            min_conf = conf_threshold
                        if conf < min_conf:
                            continue

                        x1, y1, x2, y2 = map(int, xyxy)
                        w = x2 - x1
                        h = y2 - y1

                        if label == "person":
                            has_person = True
                            person_boxes.append([x1, y1, w, h])
                            person_tracks.append({
                                "track_id": track_id,
                                "box": [x1, y1, w, h],
                                "confidence": conf,
                            })
                        elif label == "cell phone":
                            has_phone = True
                            phone_boxes.append([x1, y1, w, h])
                        elif label in ["laptop", "monitor", "keyboard"]:
                            has_laptop = True
                            laptop_boxes.append([x1, y1, w, h])
                        elif label == "book":
                            has_book = True
                            book_boxes.append([x1, y1, w, h])

                        detected_objects.append({
                            "class_id": cls_id,
                            "label": label,
                            "confidence": round(conf, 2),
                            "track_id": track_id,
                            "box": [x1, y1, w, h]
                        })

            if len(person_tracks) > 1:
                person_tracks, person_boxes, detected_objects = self._dedup_person_tracks(
                    person_tracks, detected_objects
                )
                has_person = len(person_tracks) > 0

            return {
                "has_person": has_person,
                "has_phone": has_phone,
                "has_laptop": has_laptop,
                "has_book": has_book,
                "person_boxes": person_boxes,
                "person_tracks": person_tracks,
                "laptop_boxes": laptop_boxes,
                "phone_boxes": phone_boxes,
                "book_boxes": book_boxes,
                "objects": detected_objects
            }
        except Exception as err:
            print(f"[OBJECT DETECTOR] Inference error: {err}")
            return {
                "has_person": False,
                "has_phone": False,
                "has_laptop": False,
                "has_book": False,
                "person_boxes": [],
                "person_tracks": [],
                "laptop_boxes": [],
                "phone_boxes": [],
                "book_boxes": [],
                "objects": []
            }

    @staticmethod
    def _dedup_person_tracks(person_tracks: List[Dict], detected_objects: List[Dict]):
        """Suppresses duplicate/nested person boxes on the same person without merging stacked rows."""
        ordered = sorted(person_tracks, key=lambda t: t.get("confidence", 0.0), reverse=True)
        kept = []
        dropped_boxes = []
        for tr in ordered:
            px, py, pw, ph = tr["box"]
            pa = max(1, pw * ph)
            is_dup = False
            for k in kept:
                kx, ky, kw, kh = k["box"]
                ka = max(1, kw * kh)
                ix1, iy1 = max(px, kx), max(py, ky)
                ix2, iy2 = min(px + pw, kx + kw), min(py + ph, ky + kh)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter <= 0:
                    continue
                iou = inter / float(pa + ka - inter)
                contain_p = inter / float(pa)
                if iou >= 0.45 or contain_p >= 0.68:
                    is_dup = True
                    break
            if is_dup:
                dropped_boxes.append((tr.get("track_id"), tr["box"]))
            else:
                kept.append({
                    "track_id": tr.get("track_id"),
                    "box": tr["box"],
                    "confidence": round(float(tr.get("confidence", 0.0)), 2),
                })

        if dropped_boxes:
            filtered_objs = []
            for obj in detected_objects:
                if obj.get("label") == "person" and (obj.get("track_id"), obj.get("box")) in dropped_boxes:
                    continue
                filtered_objs.append(obj)
            detected_objects = filtered_objs
        return kept, [k["box"] for k in kept], detected_objects

    def count_persons_static(self, frame: np.ndarray, cctv_mode: bool = True) -> int:
        """
        Stateless person count on a single frame using predict() (does not mutate ByteTrack state).
        Used for one-time full-video scanning of Total People.
        """
        if frame is None:
            return 0
        if self.model is None:
            self._init_model()
            if self.model is None:
                return 0
        try:
            use_pt = cctv_mode and (not self._prefer_ncnn())
            active_model = (self._get_pt_model() if use_pt else None) or self.model
            imgsz = 960 if (use_pt and active_model is self._pt_model) else 640
            min_conf = 0.12 if cctv_mode else 0.28
            fh, fw = frame.shape[:2]
            min_w = max(16, int(fw * 0.024))
            min_h = max(24, int(fh * 0.055))
            min_area = max(600, int(fw * fh * 0.0022))

            results = active_model.predict(
                source=frame,
                imgsz=imgsz,
                rect=bool(use_pt and active_model is self._pt_model),
                conf=min_conf,
                verbose=False,
            )
            person_tracks = []
            if results and len(results) > 0:
                for box in results[0].boxes:
                    if int(box.cls[0].item()) != 0:
                        continue
                    conf = float(box.conf[0].item())
                    if conf < min_conf:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                    if bw < min_w or bh < min_h or (bw * bh) < min_area:
                        continue
                    person_tracks.append({
                        "track_id": None,
                        "box": [x1, y1, bw, bh],
                        "confidence": conf,
                    })
            if len(person_tracks) > 1:
                person_tracks, _, _ = self._dedup_person_tracks(person_tracks, [])
            return len(person_tracks)
        except Exception:
            return 0

    def detect_poses(self, frame: np.ndarray, conf_threshold: float = 0.25) -> List[Dict]:
        """
        Runs YOLOv8n-Pose (17 COCO keypoints) to estimate upper-body posture,
        head-down slouching, and back/side orientation in CCTV view.
        """
        if self.pose_model is None:
            return []
        try:
            results = self.pose_model.predict(source=frame, imgsz=320, conf=conf_threshold, verbose=False)
            poses = []
            if not results or len(results) == 0:
                return poses

            r = results[0]
            if r.boxes is None or r.keypoints is None:
                return poses

            kpts_xy = r.keypoints.xy.cpu().numpy() if hasattr(r.keypoints, "xy") else None
            kpts_conf = r.keypoints.conf.cpu().numpy() if getattr(r.keypoints, "conf", None) is not None else None
            if kpts_xy is None:
                return poses

            for idx, box in enumerate(r.boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                w, h = max(1, x2 - x1), max(1, y2 - y1)
                pts = kpts_xy[idx]
                confs = kpts_conf[idx] if kpts_conf is not None else np.ones(len(pts))

                # Compact upper-body keypoints (0..10: nose, eyes, ears, shoulders, elbows, wrists)
                upper_kpts = [
                    [round(float(pts[k][0]), 1), round(float(pts[k][1]), 1), round(float(confs[k]), 2)]
                    for k in range(min(11, len(pts)))
                ]

                nose_conf = float(confs[0]) if len(confs) > 0 else 0.0
                l_sh_y, r_sh_y = float(pts[5][1]), float(pts[6][1])
                sh_conf = min(float(confs[5]), float(confs[6]))
                sh_mid_y = (l_sh_y + r_sh_y) / 2.0
                nose_y = float(pts[0][1])

                # Slouch / bowed head if nose drops close to or below shoulder line
                head_down = bool(sh_conf > 0.35 and nose_conf > 0.35 and (sh_mid_y - nose_y) < h * 0.06)
                facing_away = bool(sh_conf > 0.35 and nose_conf < 0.25)

                # Hand/wrist raised near ear/cheek (catches phone calls even when dark hair/hand hides the phone)
                hand_near_ear = False
                if sh_conf > 0.30:
                    head_pts = [(float(pts[k][0]), float(pts[k][1])) for k in (0, 3, 4) if float(confs[k]) > 0.25]
                    for w_idx in (9, 10):
                        if float(confs[w_idx]) > 0.35:
                            wx, wy = float(pts[w_idx][0]), float(pts[w_idx][1])
                            if wy < sh_mid_y and any(np.hypot(wx - hx, wy - hy) < w * 0.32 for hx, hy in head_pts):
                                hand_near_ear = True
                                break

                poses.append({
                    "box": [x1, y1, w, h],
                    "keypoints": upper_kpts,
                    "head_down": head_down,
                    "facing_away": facing_away,
                    "hand_near_ear": hand_near_ear,
                })
            return poses
        except Exception as err:
            print(f"[OBJECT DETECTOR] Pose inference error: {err}")
            return []
