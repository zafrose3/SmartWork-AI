"""
Comprehensive Verification Script for Multi-Angle Face Registration & Omnidirectional Recognition
Tests:
1. FaceEngine multi-angle registration (dict, list, single array)
2. Cosine similarity matching across all 5 angles (front, left, right, top, bottom)
3. SQLite database persistence of multi-angle embeddings & reload_enrolled_faces()
4. API endpoint /api/kiosk/register-face multi-angle handling
"""

import os
import sys
import json
import base64
import cv2
import numpy as np
from fastapi.testclient import TestClient

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edge_device.face_engine import FaceEngine
from server.database import (
    init_db, get_connection, register_employee_face, get_enrolled_faces_dict
)
from server.api import app, reload_enrolled_faces, get_face_engine

def generate_synthetic_embedding(seed: int) -> np.ndarray:
    """Generates a normalized 128-D embedding vector."""
    np.random.seed(seed)
    vec = np.random.randn(1, 128).astype(np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm

def create_synthetic_face_image() -> str:
    """Generates a small test JPEG image encoded as base64."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    # Draw simple face-like pattern
    cv2.circle(img, (100, 100), 70, (200, 200, 200), -1)
    cv2.circle(img, (75, 80), 8, (20, 20, 20), -1)
    cv2.circle(img, (125, 80), 8, (20, 20, 20), -1)
    cv2.ellipse(img, (100, 130), (30, 15), 0, 0, 180, (20, 20, 20), 4)
    _, buffer = cv2.imencode('.jpg', img)
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode('utf-8')

def test_multi_angle_face_engine():
    print("\n--- Test 1: FaceEngine Multi-Angle Registration & Matching ---")
    engine = FaceEngine()

    emp_id = "TEST_EMP_01"
    
    # 5 distinct angle embeddings for the employee
    angles = ["front", "left", "right", "top", "bottom"]
    emp_embeddings = {}
    for idx, angle in enumerate(angles):
        emp_embeddings[angle] = generate_synthetic_embedding(100 + idx).tolist()[0]

    # Register as dict
    engine.register_embedding(emp_id, emp_embeddings)
    assert emp_id in engine.enrolled_faces
    assert len(engine.enrolled_faces[emp_id]) == 5
    print(f"✅ Successfully registered {len(engine.enrolled_faces[emp_id])} angle vectors for {emp_id}")

    # Now test matching each angle:
    for idx, angle in enumerate(angles):
        # Slightly perturb the vector to simulate real-world query with slight variation (cosine ~ 0.95)
        base_vec = np.array(emp_embeddings[angle], dtype=np.float32).reshape(1, 128)
        noise = (np.random.randn(1, 128).astype(np.float32) * 0.05)
        query_vec = base_vec + noise
        query_vec = query_vec / np.linalg.norm(query_vec)

        matched_id, score = engine.identify_face(query_vec)
        print(f"  Testing query angle '{angle}': matched={matched_id}, score={score:.4f}")
        assert matched_id == emp_id, f"Failed matching angle {angle}: got {matched_id}"
        assert score > 0.80, f"Expected high score for angle {angle}, got {score}"

    # Test unknown face
    unknown_vec = generate_synthetic_embedding(9999)
    matched_id, score = engine.identify_face(unknown_vec)
    print(f"  Testing unknown face: matched={matched_id}, score={score:.4f}")
    assert matched_id == "Unknown"
    print("✅ Multi-angle recognition passed for all 5 poses (Front, Left, Right, Tilt Up, Tilt Down)!")

def test_database_persistence_and_reload():
    print("\n--- Test 2: Database Multi-Angle Storage & Reload ---")
    init_db()

    emp_id = "TEST_DB_02"
    angles = ["front", "left", "right", "top", "bottom"]
    multi_angle_dict = {
        angle: generate_synthetic_embedding(200 + i).tolist()[0]
        for i, angle in enumerate(angles)
    }

    # Register in database
    register_employee_face(
        emp_id=emp_id,
        name="Sarah Connor",
        role="DevOps Lead",
        department="Platform",
        workstation="WS-02",
        embedding=multi_angle_dict
    )

    # Retrieve from database
    enrolled_dict = get_enrolled_faces_dict()
    assert emp_id in enrolled_dict, "Employee not found in enrolled dict"
    stored_embedding = enrolled_dict[emp_id]["embedding"]
    assert isinstance(stored_embedding, dict), f"Expected dict, got {type(stored_embedding)}"
    assert set(stored_embedding.keys()) == set(angles), "Missing angles in stored embedding"
    print(f"✅ Stored multi-angle embedding in SQLite with angles: {list(stored_embedding.keys())}")

    # Test reload_enrolled_faces() into FaceEngine
    engine = get_face_engine()
    reload_enrolled_faces()
    assert emp_id in engine.enrolled_faces
    assert len(engine.enrolled_faces[emp_id]) == 5
    print(f"✅ Reloaded {len(engine.enrolled_faces[emp_id])} angle vectors into global FaceEngine")

    # Clean up test user
    conn = get_connection()
    conn.cursor().execute("DELETE FROM employees WHERE emp_id = ?", (emp_id,))
    conn.commit()
    conn.close()
    reload_enrolled_faces()
    print("✅ Cleanup complete.")

def test_kiosk_api_endpoint():
    print("\n--- Test 3: Kiosk API Endpoint with Multi-Angle Payload ---")
    client = TestClient(app)

    # Set mock session cookie for authentication
    client.cookies.set("smartwork_session", "admin")

    b64_img = create_synthetic_face_image()
    payload = {
        "emp_id": "TEST_API_03",
        "name": "Alex Mercer",
        "role": "Security Researcher",
        "department": "Cyber",
        "workstation": "WS-03",
        "images": {
            "front": b64_img,
            "left": b64_img,
            "right": b64_img,
            "top": b64_img,
            "bottom": b64_img
        }
    }

    # Note: synthetic drawn circles might not be recognized by ONNX YuNet if trained strictly on human faces,
    # but the API schema and validation path should handle the images payload gracefully.
    response = client.post("/api/kiosk/register-face", json=payload)
    print(f"  API Response Status: {response.status_code}")
    data = response.json()
    print(f"  API Response Body: {data}")

    # Either 200 (if detected) or 400 (if synthetic face not detected by YuNet)
    # The key test is that the endpoint accepts and processes `images` dict without 422 Unprocessable Entity!
    assert response.status_code in [200, 400], f"Unexpected status: {response.status_code}"
    print("✅ API endpoint accepted multi-angle schema successfully!")

if __name__ == "__main__":
    test_multi_angle_face_engine()
    test_database_persistence_and_reload()
    test_kiosk_api_endpoint()
    print("\n=======================================================")
    print("ALL MULTI-ANGLE REGISTRATION & RECOGNITION TESTS PASSED")
    print("=======================================================\n")
