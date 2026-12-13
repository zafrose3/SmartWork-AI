"""
SmartWork AI - Face Recognition Engine
Uses OpenCV Zoo YuNet (Face Detection) + SFace (Feature Extraction & Matching)
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Any, Union

class FaceEngine:
    def __init__(
        self,
        yunet_model_path: Optional[str] = None,
        sface_model_path: Optional[str] = None,
        score_threshold: float = 0.42,
        nms_threshold: float = 0.3,
        cosine_threshold: float = 0.36
    ):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        default_yunet = os.path.join(base_dir, "models", "face_detection_yunet_2023mar.onnx")
        default_sface = os.path.join(base_dir, "models", "face_recognition_sface_2021dec.onnx")

        self.yunet_path = yunet_model_path or default_yunet
        self.sface_path = sface_model_path or default_sface
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.cosine_threshold = cosine_threshold

        self.detector = None
        self.recognizer = None
        self._current_input_size = (320, 320)
        self.enrolled_faces: Dict[str, List[np.ndarray]] = {}

        self._init_models()

    def _init_models(self):
        if not os.path.exists(self.yunet_path) or not os.path.exists(self.sface_path):
            raise FileNotFoundError(
                f"Models not found.\nYuNet: {self.yunet_path}\nSFace: {self.sface_path}\n"
                f"Please ensure models are downloaded into the models/ folder."
            )

        self.detector = cv2.FaceDetectorYN.create(
            self.yunet_path,
            "",
            self._current_input_size,
            self.score_threshold,
            self.nms_threshold,
            5000
        )
        self.recognizer = cv2.FaceRecognizerSF.create(self.sface_path, "")

    def update_input_size(self, width: int, height: int):
        if (width, height) != self._current_input_size:
            self._current_input_size = (width, height)
            self.detector.setInputSize((width, height))

    def detect_faces(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect faces using YuNet.
        Returns list of dicts with:
          - 'bbox': [x, y, w, h] (int)
          - 'landmarks': 5 points (right eye, left eye, nose tip, right mouth corner, left mouth corner)
          - 'score': confidence (float)
          - 'raw_face': full 15-dim numpy array from YuNet
        """
        h, w = frame.shape[:2]
        self.update_input_size(w, h)

        retval, faces = self.detector.detect(frame)
        results = []

        if faces is not None and len(faces) > 0:
            for face in faces:
                x, y, fw, fh = map(int, face[0:4])
                # Clamp to frame bounds
                x = max(0, x)
                y = max(0, y)
                fw = min(w - x, fw)
                fh = min(h - y, fh)

                landmarks = face[4:14].reshape((5, 2))
                score = float(face[14])

                results.append({
                    "bbox": [x, y, fw, fh],
                    "landmarks": landmarks,
                    "score": score,
                    "raw_face": face
                })

        return results

    def extract_feature(self, frame: np.ndarray, raw_face: np.ndarray) -> np.ndarray:
        """
        Align face and extract 128-D numerical embedding using SFace.
        """
        aligned_face = self.recognizer.alignCrop(frame, raw_face)
        feature = self.recognizer.feature(aligned_face)
        return feature

    def enroll_employee(self, emp_id: str, frame: np.ndarray) -> bool:
        """
        Enrolls an employee by detecting their face in the provided frame,
        extracting the embedding, and saving it into local memory.
        """
        faces = self.detect_faces(frame)
        if not faces:
            return False

        # Pick largest face
        faces.sort(key=lambda f: f["bbox"][2] * f["bbox"][3], reverse=True)
        primary_face = faces[0]
        feature = self.extract_feature(frame, primary_face["raw_face"])
        if emp_id not in self.enrolled_faces:
            self.enrolled_faces[emp_id] = []
        elif isinstance(self.enrolled_faces[emp_id], np.ndarray):
            self.enrolled_faces[emp_id] = [self.enrolled_faces[emp_id]]
        self.enrolled_faces[emp_id].append(feature)
        return True

    def register_embedding(self, emp_id: str, embedding: Any):
        """
        Directly registers 128-D embedding(s) for an employee.
        Supports:
        - Single vector (1D or 2D numpy array or list of floats)
        - List of vectors (multi-angle / multi-sample)
        - Dict of angle vectors: {"front": [...], "left": [...], "right": [...], "top": [...], "bottom": [...]}
        Normalizes internal representation to List[np.ndarray], each shaped (1, 128).
        """
        vectors: List[np.ndarray] = []

        if isinstance(embedding, dict):
            for angle_name, vec in embedding.items():
                if vec is not None:
                    arr = np.array(vec, dtype=np.float32)
                    if arr.ndim == 1:
                        arr = arr.reshape(1, -1)
                    if arr.size == 128:
                        vectors.append(arr)
        elif isinstance(embedding, list):
            # Check if it's a list of vectors or a single 128-element vector
            if len(embedding) > 0 and isinstance(embedding[0], (list, np.ndarray)):
                for vec in embedding:
                    arr = np.array(vec, dtype=np.float32)
                    if arr.ndim == 1:
                        arr = arr.reshape(1, -1)
                    if arr.size == 128:
                        vectors.append(arr)
            else:
                arr = np.array(embedding, dtype=np.float32)
                if arr.ndim == 1:
                    arr = arr.reshape(1, -1)
                if arr.size == 128:
                    vectors.append(arr)
        elif isinstance(embedding, np.ndarray):
            arr = embedding.astype(np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            vectors.append(arr)

        if vectors:
            self.enrolled_faces[emp_id] = vectors

    def identify_face(self, feature: np.ndarray) -> Tuple[str, float]:
        """
        Compare extracted feature with enrolled employee embeddings.
        Supports multi-angle profiles (front, left, right, top, bottom).
        Matches against all enrolled angle vectors for each employee and selects the highest cosine similarity.
        Returns (emp_id, cosine_score). If no match above threshold, returns ("Unknown", best_score).
        """
        if not self.enrolled_faces:
            return "Unknown", 0.0

        best_id = "Unknown"
        best_score = -1.0

        for emp_id, enrolled_entry in self.enrolled_faces.items():
            if isinstance(enrolled_entry, np.ndarray):
                vectors = [enrolled_entry]
            elif isinstance(enrolled_entry, list):
                vectors = enrolled_entry
            else:
                continue

            for enrolled_feat in vectors:
                score = self.recognizer.match(
                    feature, enrolled_feat, cv2.FaceRecognizerSF_FR_COSINE
                )
                if score > best_score:
                    best_score = score
                    if score >= self.cosine_threshold:
                        best_id = emp_id

        return best_id, float(max(0.0, best_score))
