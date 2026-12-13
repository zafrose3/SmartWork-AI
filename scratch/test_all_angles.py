"""
Test all-angle (front, side, profile, back) workstation detection
"""

import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edge_device.object_detector import WorkstationObjectDetector
from edge_device.activity_analyzer import ActivityAnalyzer

def test_all_angles():
    print("--- 1. Testing WorkstationObjectDetector for Person class ---")
    detector = WorkstationObjectDetector()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = detector.detect(frame)
    assert "has_person" in res, "Missing has_person in detector"
    assert "person_boxes" in res, "Missing person_boxes in detector"
    print(f" Object detector supports person detection: {res['has_person']}")

    print("\n--- 2. Testing ActivityAnalyzer with Profile / Side View ---")
    analyzer = ActivityAnalyzer()

    # Case A: Person detected from side/back (num_faces = 0, but has_person = True) at laptop
    res_side = analyzer.analyze_frame(
        faces=[],  # No frontal face detected because camera views worker from side/profile
        frame_shape=(480, 640),
        detected_objects={
            "has_person": True,
            "person_boxes": [[150, 100, 200, 320]],
            "has_laptop": True,
            "laptop_boxes": [[250, 280, 180, 120]],
            "has_phone": False
        },
        camera_mode="cctv"
    )
    print(f"Side/Profile worker at laptop -> State: {res_side['current_state']}")
    print(f"Is Profile View: {res_side.get('is_profile_view')}")
    assert res_side['current_state'] == "Screen-facing (Working)", f"Expected Working, got {res_side['current_state']}"
    assert res_side['is_profile_view'] == True, "Expected is_profile_view to be True"

    # Case B: Person detected from side/profile, but holding a phone -> Doomscrolling
    res_phone = analyzer.analyze_frame(
        faces=[],
        frame_shape=(480, 640),
        detected_objects={
            "has_person": True,
            "person_boxes": [[150, 100, 200, 320]],
            "has_laptop": True,
            "has_phone": True
        },
        camera_mode="cctv"
    )
    print(f"Side/Profile worker with phone -> State: {res_phone['current_state']}")
    assert res_phone['current_state'] == "Doomscrolling (Phone Distraction)", f"Expected Doomscrolling, got {res_phone['current_state']}"

    # Case C: True absence (Neither face nor person anywhere in frame)
    # The system has a 5-frame debounce filter to avoid momentary flicker
    for _ in range(5):
        res_absent = analyzer.analyze_frame(
            faces=[],
            frame_shape=(480, 640),
            detected_objects={
                "has_person": False,
                "person_boxes": [],
                "has_laptop": True,
                "has_phone": False
            },
            camera_mode="cctv"
        )
    print(f"Empty workstation after debounce (no person, no face) -> State: {res_absent['current_state']}")
    assert res_absent['current_state'] == "Workstation Absence (Away)", f"Expected Absence, got {res_absent['current_state']}"

    print("\n ALL ALL-ANGLE & PROFILE DETECTION TESTS PASSED!")

if __name__ == "__main__":
    test_all_angles()
