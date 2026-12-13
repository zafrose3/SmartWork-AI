"""
Verification script for Phone Audio Recording / Phone Call Detection
Tests:
1. Object detection sensitivity on horizontal/tilted phone held at mouth
2. Activity classification for Phone Call / Audio Note
3. Proximity check between phone and lower face / mouth region
"""

import os
import sys
import cv2
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edge_device.object_detector import WorkstationObjectDetector
from edge_device.face_engine import FaceEngine
from edge_device.activity_analyzer import ActivityAnalyzer

def test_phone_audio_detection():
    print("\n--- Test: Phone Audio Recording / Phone Call Detection ---")
    img_path = r"C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/ffb2e989-f232-48ba-b8fe-70e3f1c67e3f/.user_uploaded/media_1795503707299_227c5bd4.jpg"
    img = cv2.imread(img_path)
    assert img is not None, "Failed to load test image"
    h, w = img.shape[:2]

    detector = WorkstationObjectDetector()
    det = detector.detect(img, conf_threshold=0.25)
    print(f"Detected objects: {[(o['label'], o['confidence']) for o in det['objects']]}")
    assert det["has_phone"] is True, "Phone should be detected at audio-recording sensitivity"
    assert len(det["phone_boxes"]) > 0

    engine = FaceEngine()
    faces = engine.detect_faces(img)
    assert len(faces) > 0, "Face should be detected"
    print(f"Face bbox: {faces[0]['bbox']}")

    analyzer = ActivityAnalyzer()
    res = analyzer.analyze_frame(faces, (h, w), frame=img, detected_objects=det, camera_mode="webcam")
    print(f"Classified Activity State: '{res['current_state']}' with confidence {res['confidence']}")

    assert "Phone" in res["current_state"] or "Audio" in res["current_state"], f"Expected Phone/Audio state, got {res['current_state']}"
    assert res["current_state"] == "Phone Call / Audio Note (Distraction)", f"Unexpected state: {res['current_state']}"
    print("✅ Successfully classified as Phone Call / Audio Note (Distraction)!")

if __name__ == "__main__":
    test_phone_audio_detection()
