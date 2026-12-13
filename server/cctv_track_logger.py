"""
SmartWork AI - Lightweight CCTV Per-Track Clip Logger
Logs ByteTrack person metadata and padded 224x224 person crops asynchronously
during live CCTV sessions with zero 3D/I3D inference overhead.
"""

import json
import os
import queue
import shutil
import threading
import time
from typing import Dict, List, Optional

import cv2
import numpy as np


DEFAULT_CLIPS_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "session_clips"
)


class CCTVTrackLogger:
    """
    Asynchronous per-track metadata and padded-crop logger for live CCTV sessions.
    """

    def __init__(
        self,
        clips_root: str = DEFAULT_CLIPS_ROOT,
        crop_size: int = 224,
        pad_ratio: float = 0.15,
        jpeg_quality: int = 75,
        sample_stride: Optional[int] = None,
        max_frames_per_track: Optional[int] = None,
        max_total_clips: Optional[int] = None,
        max_sessions_retained: Optional[int] = None,
    ):
        self.clips_root = clips_root
        self.crop_size = crop_size
        self.pad_ratio = pad_ratio
        self.jpeg_quality = jpeg_quality
        self.sample_stride = max(1, int(sample_stride if sample_stride is not None else os.getenv("CCTV_CLIP_SAMPLE_STRIDE", "2")))
        self.max_frames_per_track = max(1, int(max_frames_per_track if max_frames_per_track is not None else os.getenv("CCTV_MAX_FRAMES_PER_TRACK", "300")))
        self.max_total_clips = max(1, int(max_total_clips if max_total_clips is not None else os.getenv("CCTV_MAX_SESSION_CLIPS", "3000")))
        self.max_sessions_retained = max(1, int(max_sessions_retained if max_sessions_retained is not None else os.getenv("CCTV_MAX_SESSIONS_RETAINED", "5")))

        self._lock = threading.RLock()
        self._session_id: Optional[str] = None
        self._session_dir: Optional[str] = None
        self._meta_path: Optional[str] = None
        self._frame_counter: int = 0
        self._total_clips_logged: int = 0
        self._track_seen_counts: Dict[int, int] = {}
        self._track_frame_counts: Dict[int, int] = {}

        self._write_queue: "queue.Queue[Optional[Dict]]" = queue.Queue(maxsize=256)
        self._worker = threading.Thread(target=self._writer_loop, daemon=True)
        self._worker.start()

    def _prune_old_sessions(self) -> None:
        if not os.path.isdir(self.clips_root):
            return
        try:
            session_dirs = sorted(
                [
                    os.path.join(self.clips_root, d)
                    for d in os.listdir(self.clips_root)
                    if d.startswith("cctv_") and os.path.isdir(os.path.join(self.clips_root, d))
                ]
            )
            while len(session_dirs) > self.max_sessions_retained:
                oldest = session_dirs.pop(0)
                shutil.rmtree(oldest, ignore_errors=True)
        except Exception as exc:
            print(f"[CCTV TRACK LOGGER] Retention prune warning: {exc}")

    def _ensure_session(self) -> str:
        if self._session_dir is None:
            self.start_new_session()
        return self._session_dir  # type: ignore[return-value]

    def start_new_session(self, session_id: Optional[str] = None) -> str:
        with self._lock:
            sid = session_id or time.strftime("cctv_%Y%m%d_%H%M%S")
            sdir = os.path.join(self.clips_root, sid)
            os.makedirs(sdir, exist_ok=True)
            self._session_id = sid
            self._session_dir = sdir
            self._meta_path = os.path.join(sdir, "metadata.jsonl")
            self._frame_counter = 0
            self._total_clips_logged = 0
            self._track_seen_counts.clear()
            self._track_frame_counts.clear()
            self._prune_old_sessions()
            return sdir

    def get_active_session_dir(self) -> Optional[str]:
        with self._lock:
            return self._session_dir

    def get_active_session_id(self) -> Optional[str]:
        with self._lock:
            return self._session_id

    def _compute_padded_crop(
        self, frame: np.ndarray, bbox: List[int]
    ) -> Optional[tuple]:
        h_img, w_img = frame.shape[:2]
        if len(bbox) != 4:
            return None
        x, y, w, h = [int(v) for v in bbox]
        if w <= 4 or h <= 4:
            return None

        pad_x = int(w * self.pad_ratio)
        pad_y = int(h * self.pad_ratio)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w_img, x + w + pad_x)
        y2 = min(h_img, y + h + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        resized = cv2.resize(
            crop, (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR
        )
        return resized, [x1, y1, x2, y2]

    def log_frame(
        self,
        frame: np.ndarray,
        cctv_persons: List[Dict],
        timestamp: Optional[float] = None,
    ) -> None:
        """
        Non-blocking enqueue of per-track padded crops and live labels.
        Never runs heavy inference on the live capture path.
        """
        if frame is None or not cctv_persons:
            return

        ts = float(timestamp if timestamp is not None else time.time())
        with self._lock:
            sdir = self._ensure_session()
            meta_path = self._meta_path
            sid = self._session_id
            self._frame_counter += 1
            frame_idx = self._frame_counter

        for person in cctv_persons:
            track_id = person.get("track_id")
            bbox = person.get("bbox")
            if track_id is None or not bbox:
                continue

            tid = int(track_id)
            with self._lock:
                if self._total_clips_logged >= self.max_total_clips:
                    break
                seen = self._track_seen_counts.get(tid, 0)
                self._track_seen_counts[tid] = seen + 1
                if seen % self.sample_stride != 0:
                    continue
                count = self._track_frame_counts.get(tid, 0)
                if count >= self.max_frames_per_track:
                    continue
                self._track_frame_counts[tid] = count + 1
                self._total_clips_logged += 1

            crop_res = self._compute_padded_crop(frame, bbox)
            if crop_res is None:
                continue
            resized_crop, padded_bbox = crop_res

            rel_crop = os.path.join(f"track_{tid:03d}", f"f{frame_idx:06d}.jpg")
            record = {
                "session_id": sid,
                "frame_idx": frame_idx,
                "timestamp": ts,
                "track_id": tid,
                "bbox": [int(v) for v in bbox],
                "padded_bbox": padded_bbox,
                "crop_path": rel_crop.replace("\\", "/"),
                "live_label": person.get("activity_state", "Uncertain / Desk Activity"),
                "confidence": float(person.get("confidence", 0.0)),
                "near_screen": bool(person.get("near_screen", False)),
                "near_book": bool(person.get("near_book", False)),
                "has_phone": bool(person.get("has_phone", False)),
                "needs_refinement": bool(person.get("needs_refinement", False)),
            }

            try:
                self._write_queue.put_nowait(
                    {
                        "session_dir": sdir,
                        "meta_path": meta_path,
                        "rel_crop": rel_crop,
                        "crop": resized_crop,
                        "record": record,
                    }
                )
            except queue.Full:
                # Drop gracefully if disk I/O lags behind live FPS
                pass

    def flush(self, timeout: float = 2.0) -> None:
        deadline = time.time() + timeout
        while not self._write_queue.empty() and time.time() < deadline:
            time.sleep(0.02)

    def finalize_session(self) -> Optional[str]:
        """Flushes pending writes and returns the completed session directory."""
        self.flush(timeout=3.0)
        with self._lock:
            completed = self._session_dir
            self._session_id = None
            self._session_dir = None
            self._meta_path = None
            self._frame_counter = 0
            self._total_clips_logged = 0
            self._track_seen_counts.clear()
            self._track_frame_counts.clear()
            return completed

    def _writer_loop(self) -> None:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        while True:
            item = self._write_queue.get()
            if item is None:
                break
            try:
                sdir = item["session_dir"]
                meta_path = item["meta_path"]
                abs_crop = os.path.join(sdir, item["rel_crop"])
                os.makedirs(os.path.dirname(abs_crop), exist_ok=True)
                ok, buf = cv2.imencode(".jpg", item["crop"], encode_params)
                if ok:
                    with open(abs_crop, "wb") as f:
                        f.write(buf.tobytes())
                    with open(meta_path, "a", encoding="utf-8") as mf:
                        mf.write(json.dumps(item["record"]) + "\n")
            except Exception as exc:
                print(f"[CCTV TRACK LOGGER] Write warning: {exc}")
            finally:
                self._write_queue.task_done()


_global_track_logger: Optional[CCTVTrackLogger] = None


def get_cctv_track_logger() -> CCTVTrackLogger:
    global _global_track_logger
    if _global_track_logger is None:
        _global_track_logger = CCTVTrackLogger()
    return _global_track_logger
