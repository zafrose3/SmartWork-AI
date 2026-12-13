import sys
sys.path.append('.')
import cv2
import numpy as np
from server.api import get_face_engine
from server.database import get_connection

engine = get_face_engine()

# Load Amrisha's image
img_path = 'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/.user_uploaded/media_1795367608870_c9f5d00c.jpg'
frame = cv2.imread(img_path)

faces = engine.detect_faces(frame)
if faces:
    primary_face = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
    feature = engine.extract_feature(frame, primary_face["raw_face"])
    
    # Test identify_face
    matched_id, score = engine.identify_face(feature)
    print(f"Biometric matching test against enrolled gallery:")
    print(f"  Matched ID: {matched_id}")
    print(f"  Confidence Score: {score:.3f}")
    
    # Simulate duplicate check if attempting to register under new ID 'EMP999'
    attempt_id = "EMP999"
    if matched_id != "Unknown" and matched_id != attempt_id:
        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT name, workstation FROM employees WHERE emp_id = ?", (matched_id,))
        row = cur.fetchone()
        conn.close()
        name = row["name"] if row else matched_id
        ws = row["workstation"] if row else "WS-01"
        print(f"  [BLOCKED]: Duplicate registration intercepted! Already registered as '{name}' ({matched_id} on {ws}).")
    else:
        print(f"  [ALLOWED]: Face not in system.")
else:
    print("No faces detected in test frame.")
