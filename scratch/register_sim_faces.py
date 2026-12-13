import os
import cv2
import numpy as np
from edge_device.face_engine import FaceEngine
from edge_device.object_detector import WorkstationObjectDetector
from edge_device.activity_analyzer import ActivityAnalyzer
from server.database import init_db, register_employee_face, get_enrolled_faces_dict

def register_classroom_faces():
    init_db()
    img = cv2.imread("simulation/classroom_people.png")
    if img is None:
        raise RuntimeError("Could not read simulation/classroom_people.png")

    engine = FaceEngine(score_threshold=0.55)
    faces = engine.detect_faces(img)
    # Sort top-to-bottom rows, then left-to-right
    faces.sort(key=lambda f: (f["bbox"][1] // 120, f["bbox"][0]))

    print(f"Detected {len(faces)} faces in classroom_people.png")
    preview = img.copy()

    for idx, f in enumerate(faces, start=1):
        emp_id = f"SIM{idx:03d}"
        name = f"Person {idx}"
        feat = engine.extract_feature(img, f["raw_face"])
        register_employee_face(
            emp_id=emp_id,
            name=name,
            role="Student",
            department="Classroom",
            workstation="WS-01",
            embedding={"front": feat.tolist()}
        )
        x, y, w, h = f["bbox"]
        cv2.rectangle(preview, (x, y), (x + w, y + h), (16, 185, 129), 3)
        cv2.rectangle(preview, (x, max(0, y - 28)), (x + 130, y), (16, 185, 129), -1)
        cv2.putText(preview, name, (x + 6, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        print(f"  Registered {emp_id}: {name} (bbox={f['bbox']})")

    cv2.imwrite("simulation/registered_faces_preview.jpg", preview)
    return len(faces)

if __name__ == "__main__":
    register_classroom_faces()
