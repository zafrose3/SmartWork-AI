"""
Verification Script for Employee Deletion Pipeline & Biometric Face Engine Cache Invalidation
Tests:
1. Creation of employee with facial embeddings in SQLite.
2. Verification of enrollment in FaceEngine memory.
3. DELETE /api/employees/{emp_id} execution via TestClient.
4. Database record removal check.
5. FaceEngine memory cleanup check (un-enrollment).
6. Verification that duplicate detection no longer blocks this face after deletion.
7. Verification of 404 response on unknown employee ID.
"""

import os
import sys
import numpy as np
from fastapi.testclient import TestClient

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.database import init_db, get_connection, register_employee_face, get_enrolled_faces_dict
from server.api import app, reload_enrolled_faces, get_face_engine

def generate_synthetic_embedding(seed: int) -> np.ndarray:
    np.random.seed(seed)
    vec = np.random.randn(1, 128).astype(np.float32)
    return vec / np.linalg.norm(vec)

def test_delete_employee_pipeline():
    print("\n--- Test: Employee Deletion & Cache Invalidation Pipeline ---")
    init_db()
    client = TestClient(app)
    engine = get_face_engine()

    test_emp_id = "EMP_DEL_99"
    test_emp_name = "Marcus Aurelius"
    test_vec = generate_synthetic_embedding(777).tolist()[0]
    multi_angle_embeddings = {
        "front": test_vec,
        "left": test_vec
    }

    # 1. Register employee in DB
    register_employee_face(
        emp_id=test_emp_id,
        name=test_emp_name,
        role="Philosopher Lead",
        department="Strategy",
        workstation="WS-04",
        embedding=multi_angle_embeddings
    )
    reload_enrolled_faces()

    # 2. Verify enrolled in DB and FaceEngine
    assert test_emp_id in get_enrolled_faces_dict(), "Employee not found in DB"
    assert test_emp_id in engine.enrolled_faces, "Employee not loaded into FaceEngine"
    print(f"✅ Employee {test_emp_id} successfully enrolled in DB and FaceEngine memory.")

    # Check that query matches Marcus Aurelius
    query_vec = np.array(test_vec, dtype=np.float32).reshape(1, 128)
    matched_id, score = engine.identify_face(query_vec)
    assert matched_id == test_emp_id
    assert score > 0.99
    print(f"✅ Pre-deletion match confirmed: matched={matched_id}, score={score:.4f}")

    # 3. Call DELETE /api/employees/{test_emp_id}
    response = client.delete(f"/api/employees/{test_emp_id}")
    print(f"  DELETE response status: {response.status_code}")
    data = response.json()
    print(f"  DELETE response body: {data}")
    assert response.status_code == 200
    assert data["success"] is True

    # 4. Verify employee is removed from SQLite
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT emp_id FROM employees WHERE emp_id = ?", (test_emp_id,))
    row = cur.fetchone()
    conn.close()
    assert row is None, f"Employee {test_emp_id} was NOT deleted from SQLite!"
    print("✅ Employee successfully deleted from SQLite employees table.")

    # 5. Verify employee is removed from FaceEngine memory
    assert test_emp_id not in engine.enrolled_faces, f"Employee {test_emp_id} still exists in FaceEngine.enrolled_faces!"
    print("✅ Employee successfully wiped from FaceEngine in-memory cache.")

    # 6. Verify identify_face no longer matches this employee
    matched_id_post, score_post = engine.identify_face(query_vec)
    print(f"  Post-deletion match attempt: matched={matched_id_post}, score={score_post:.4f}")
    assert matched_id_post != test_emp_id, f"Face still matched deleted employee {test_emp_id}!"
    print("✅ Face identity correctly cleared; no duplicate block will occur.")

    # 7. Test deleting a non-existent employee returns 404
    resp_404 = client.delete("/api/employees/NON_EXISTENT_999")
    assert resp_404.status_code == 404
    print("✅ 404 returned for non-existent employee deletion.")

    print("\n=======================================================")
    print("ALL EMPLOYEE DELETION PIPELINE TESTS PASSED!")
    print("=======================================================\n")

if __name__ == "__main__":
    test_delete_employee_pipeline()
