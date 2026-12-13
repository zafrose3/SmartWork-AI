"""
Verification Script for Laptop Detection and CCTV/Webcam Adaptation in SmartWork AI
"""

import sys
import os
import cv2
import numpy as np

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edge_device.object_detector import WorkstationObjectDetector
from edge_device.activity_analyzer import ActivityAnalyzer

def test_object_detector():
    print("--- 1. Testing WorkstationObjectDetector ---")
    detector = WorkstationObjectDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = detector.detect(frame)
    assert "has_laptop" in res, "Missing has_laptop in object detector response"
    assert "has_phone" in res, "Missing has_phone in object detector response"
    assert "laptop_boxes" in res, "Missing laptop_boxes in object detector response"
    assert "objects" in res, "Missing objects in object detector response"
    print(f" Object detector fields verified: {list(res.keys())}")

def test_activity_analyzer_webcam():
    print("\n--- 2. Testing ActivityAnalyzer: Webcam Mode ---")
    analyzer = ActivityAnalyzer()

    # Worker looking straight (yaw=0, pitch=0) in webcam
    dummy_face = [{
        'bbox': [200, 100, 160, 180],
        'landmarks': np.array([[230, 150], [300, 150], [265, 180], [240, 220], [290, 220]], dtype=np.float32)
    }]
    res = analyzer.analyze_frame(dummy_face, (480, 640), camera_mode="webcam")
    print(f"Webcam looking straight -> State: {res['current_state']}, Camera Mode: {res['camera_mode']}")
    assert res['current_state'] == "Screen-facing (Working)", f"Expected Working, got {res['current_state']}"

    # Worker glancing down towards laptop keyboard/screen (downward pitch)
    # Pitch ratio offset
    dummy_face_down = [{
        'bbox': [200, 100, 160, 180],
        'landmarks': np.array([[230, 140], [300, 140], [265, 195], [240, 230], [290, 230]], dtype=np.float32)
    }]
    res_down = analyzer.analyze_frame(
        dummy_face_down, (480, 640),
        detected_objects={"has_laptop": True, "has_phone": False},
        camera_mode="webcam"
    )
    print(f"Webcam glancing down at laptop -> State: {res_down['current_state']}, Has Laptop: {res_down['has_laptop']}")
    assert res_down['current_state'] == "Screen-facing (Working)", f"Expected Working with laptop, got {res_down['current_state']}"

def test_activity_analyzer_cctv():
    print("\n--- 3. Testing ActivityAnalyzer: CCTV Mode ---")
    analyzer = ActivityAnalyzer()

    # Angled head pose typical of overhead CCTV looking down at a desk workstation
    # Yaw ~ 25 deg, Pitch ~ 35 deg
    dummy_face_cctv = [{
        'bbox': [250, 80, 70, 80],
        'landmarks': np.array([[265, 105], [305, 105], [295, 125], [270, 145], [300, 145]], dtype=np.float32)
    }]

    # Case A: CCTV WITH laptop detected
    res_with_laptop = analyzer.analyze_frame(
        dummy_face_cctv, (480, 640),
        detected_objects={"has_laptop": True, "has_phone": False, "laptop_boxes": [[200, 200, 200, 150]]},
        camera_mode="cctv"
    )
    print(f"CCTV with laptop present -> State: {res_with_laptop['current_state']}, Mode: {res_with_laptop['camera_mode']}")
    assert res_with_laptop['current_state'] == "Screen-facing (Working)", f"Expected Working in CCTV, got {res_with_laptop['current_state']}"

    # Case B: CCTV WITH laptop but worker turned completely away (yaw > 50 deg)
    dummy_face_away = [{
        'bbox': [250, 80, 70, 80],
        'landmarks': np.array([[255, 105], [315, 105], [325, 125], [260, 145], [310, 145]], dtype=np.float32)
    }]
    res_away = analyzer.analyze_frame(
        dummy_face_away, (480, 640),
        detected_objects={"has_laptop": True, "has_phone": False},
        camera_mode="cctv"
    )
    print(f"CCTV turned away from laptop -> State: {res_away['current_state']}")
    assert res_away['current_state'] == "Looking Away (Not Engaged)", f"Expected Looking Away, got {res_away['current_state']}"

    # Case C: CCTV WITH phone detected -> Doomscrolling takes priority
    res_phone = analyzer.analyze_frame(
        dummy_face_cctv, (480, 640),
        detected_objects={"has_laptop": True, "has_phone": True},
        camera_mode="cctv"
    )
    print(f"CCTV with phone distraction -> State: {res_phone['current_state']}")
    assert res_phone['current_state'] == "Doomscrolling (Phone Distraction)", f"Expected Doomscrolling, got {res_phone['current_state']}"

def test_auto_detection():
    print("\n--- 4. Testing Auto Camera Adaptation Mode ---")
    analyzer = ActivityAnalyzer()

    # Small face in frame (ratio < 0.2) + laptop -> Automatically detects CCTV
    small_face = [{
        'bbox': [200, 80, 60, 65],  # 65/480 = 0.135
        'landmarks': np.array([[215, 95], [245, 95], [230, 110], [220, 130], [240, 130]], dtype=np.float32)
    }]
    res_auto_cctv = analyzer.analyze_frame(
        small_face, (480, 640),
        detected_objects={"has_laptop": True, "has_phone": False, "laptop_boxes": [[150, 180, 180, 120]]},
        camera_mode="auto"
    )
    print(f"Auto mode with small face & laptop -> Resolved Camera Mode: {res_auto_cctv['camera_mode']}")
    assert res_auto_cctv['camera_mode'] == "cctv", f"Expected cctv, got {res_auto_cctv['camera_mode']}"

    # Large face (ratio >= 0.25) -> Automatically detects Webcam
    large_face = [{
        'bbox': [150, 60, 180, 200],  # 200/480 = 0.416
        'landmarks': np.array([[190, 110], [270, 110], [230, 145], [200, 190], [260, 190]], dtype=np.float32)
    }]
    res_auto_webcam = analyzer.analyze_frame(
        large_face, (480, 640),
        detected_objects={"has_laptop": False, "has_phone": False},
        camera_mode="auto"
    )
    print(f"Auto mode with large face -> Resolved Camera Mode: {res_auto_webcam['camera_mode']}")
    assert res_auto_webcam['camera_mode'] == "webcam", f"Expected webcam, got {res_auto_webcam['camera_mode']}"

if __name__ == "__main__":
    test_object_detector()
    test_activity_analyzer_webcam()
    test_activity_analyzer_cctv()
    test_auto_detection()
    print("\n ALL VERIFICATION TESTS PASSED SUCCESSFULLY!")
