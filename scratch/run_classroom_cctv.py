import cv2
import time
import numpy as np
from collections import Counter, defaultdict
from edge_device.face_engine import FaceEngine
from edge_device.object_detector import WorkstationObjectDetector
from edge_device.activity_analyzer import ActivityAnalyzer
from server.database import get_enrolled_faces_dict, reset_session, log_telemetry_packet

def run_cctv_simulation():
    cap = cv2.VideoCapture("simulation/classroom_cctv.mp4")
    if not cap.isOpened():
        raise RuntimeError("Could not open simulation/classroom_cctv.mp4")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {width}x{height} @ {fps:.1f} FPS, {total_frames} frames")

    out_path = "simulation/classroom_cctv_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    engine = FaceEngine(score_threshold=0.45, cosine_threshold=0.42)
    enrolled = get_enrolled_faces_dict()
    for emp_id, info in enrolled.items():
        engine.register_embedding(emp_id, info["embedding"])
    print(f"Loaded {len(enrolled)} enrolled profiles into FaceEngine.")

    detector = WorkstationObjectDetector()
    analyzer = ActivityAnalyzer()
    reset_session()

    state_counts = Counter()
    person_states = defaultdict(Counter)
    recognized_names = set()
    cached_poses = []
    frame_idx = 0
    t0 = time.time()

    # Process every 2nd frame for fast simulation while writing smooth output video
    last_scene = {"cctv_persons": [], "cctv_interactions": []}

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % 2 == 1 or frame_idx == 1:
            faces = engine.detect_faces(frame)
            detected_objects = detector.detect(frame, conf_threshold=0.25)
            person_tracks = detected_objects.get("person_tracks", [])
            is_refresh = (frame_idx % 15 == 1)

            identified_faces = []
            for idx, f in enumerate(faces):
                fx, fy, fw, fh = f["bbox"]
                fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
                cached_id = None
                if not is_refresh and person_tracks:
                    for tr in person_tracks:
                        tid = tr.get("track_id")
                        if tid is None or tid not in analyzer.track_identity_memory:
                            continue
                        px, py, pw, ph = tr["box"]
                        if (px - pw * 0.15 <= fcx <= px + pw * 1.15) and (py - ph * 0.15 <= fcy <= py + ph * 0.75):
                            cached_id = analyzer.track_identity_memory[tid]
                            break

                if cached_id:
                    fid, fname, frole, fscore = cached_id["emp_id"], cached_id["name"], cached_id["role"], 0.95
                else:
                    feat = engine.extract_feature(frame, f["raw_face"])
                    fid, fscore = engine.identify_face(feat)
                    finfo = enrolled.get(fid, {})
                    fname = finfo.get("name", "Unknown") if fid != "Unknown" else "Unknown"
                    frole = finfo.get("role", "Student") if fid != "Unknown" else "Visitor"

                if fid != "Unknown":
                    recognized_names.add(fname)
                identified_faces.append({
                    "emp_id": fid, "name": fname, "role": frole,
                    "score": round(float(fscore), 2), "bbox": f["bbox"]
                })

            if frame_idx % 4 == 1 or not cached_poses:
                cached_poses = detector.detect_poses(frame, conf_threshold=0.25)

            analysis = analyzer.analyze_frame(
                faces, (height, width),
                frame=frame,
                detected_objects=detected_objects,
                camera_mode="cctv"
            )
            last_scene = analyzer.analyze_cctv_scene(
                (height, width),
                detected_objects=detected_objects,
                identified_faces=identified_faces,
                poses=cached_poses,
                is_talking=bool(analysis.get("is_talking", False))
            )

            for p in last_scene["cctv_persons"]:
                state_counts[p["activity_state"]] += 1
                person_states[p["name"]][p["activity_state"]] += 1

        # Draw overlays on frame
        annotated = frame.copy()
        interacting_names = set()
        for inter in last_scene.get("cctv_interactions", []):
            for pn in inter.get("participants", []):
                interacting_names.add(pn)
            ix, iy, iw, ih = inter["bbox"]
            cv2.rectangle(annotated, (ix, iy), (ix + iw, iy + ih), (38, 38, 220), 3)
            lbl = f"{inter['label']} {inter['confidence']:.2f}"
            cv2.rectangle(annotated, (ix, max(0, iy - 24)), (ix + len(lbl) * 9 + 10, iy), (38, 38, 220), -1)
            cv2.putText(annotated, lbl, (ix + 5, max(16, iy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)

        for p in last_scene.get("cctv_persons", []):
            if p["activity_state"] == "Chit-Chat / Interaction" and p["name"] in interacting_names:
                continue
            px, py, pw, ph = p["bbox"]
            st = p["activity_state"]
            if "Phone" in st:
                color = (38, 38, 220)      # Red
            elif "Speaking" in st or "Chit-Chat" in st:
                color = (93, 24, 190)      # Rose
            elif "Away" in st or "Idle" in st or "Slouching" in st:
                color = (6, 119, 217)      # Amber
            else:
                color = (74, 163, 22)      # Green

            cv2.rectangle(annotated, (px, py), (px + pw, py + ph), color, 2)
            lbl = f"{p['name']} ({st}) {p['confidence']:.2f}"
            cv2.rectangle(annotated, (px, max(0, py - 22)), (px + len(lbl) * 8 + 10, py), color, -1)
            cv2.putText(annotated, lbl, (px + 4, max(15, py - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        writer.write(annotated)

    cap.release()
    writer.release()
    elapsed = time.time() - t0
    print(f"\n=== SIMULATION COMPLETE ({elapsed:.1f}s) ===")
    print(f"Output Video: {out_path}")
    print(f"Recognized Registered People ({len(recognized_names)}): {sorted(recognized_names)}")
    print("Overall Detection Counts:", dict(state_counts))
    print("\nPer-Person Breakdown:")
    for pname, cnts in sorted(person_states.items()):
        print(f"  {pname}: {dict(cnts)}")

if __name__ == "__main__":
    run_cctv_simulation()
