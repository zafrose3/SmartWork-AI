import sys
sys.path.append('.')
import cv2
from edge_device.face_engine import FaceEngine
from edge_device.activity_analyzer import ActivityAnalyzer
from edge_device.object_detector import WorkstationObjectDetector

face_engine = FaceEngine()
detector = WorkstationObjectDetector()

images = [
    ('Image 1 (Neutral Facing Screen)', 'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/.user_uploaded/media_1795367608870_c9f5d00c.jpg'),
    ('Image 2 (Looking Away)', 'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/.user_uploaded/media_1795367637984_42d687f4.jpg'),
    ('Image 3 (Phone Doomscrolling)', 'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/.user_uploaded/media_1795367657102_613e2e1b.jpg'),
    ('Image 4 (Hand covering mouth)', 'C:/Users/Amrisha Zafreen/.gemini/antigravity/brain/43ed87b0-bb40-49a6-b78d-16121b7a39d1/.user_uploaded/media_1795367718578_4d48f734.jpg'),
]

for title, path in images:
    analyzer = ActivityAnalyzer()
    img = cv2.imread(path)
    h, w = img.shape[:2]
    faces = face_engine.detect_faces(img)
    objs = detector.detect(img)
    res = analyzer.analyze_frame(faces, (h, w), detected_objects=objs)
    conf_pct = int(res['confidence'] * 100)
    print(f"=== {title} ===")
    print(f"  State: {res['current_state']} ({conf_pct}%)")
    print(f"  Head Pose: {res['head_pose']}")
    print(f"  Objects: {[o['label'] for o in objs.get('objects', [])]}")
