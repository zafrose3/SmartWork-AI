import shutil
import docx

# Backup original template
shutil.copyfile("report.docx", "scratch/report_template_backup.docx")

doc = docx.Document("report.docx")

PROJECT_TITLE = "SmartWork AI: Privacy-First CCTV Workstation & Classroom Activity Monitoring System"

REPLACEMENTS = {
    "[Enter full project title]": PROJECT_TITLE,
    "[Project Title]": PROJECT_TITLE,
    "[City]": "Chennai",
    "[Write one brief paragraph thanking the project guide, department, technical collaborators, and any data or resource providers.]": (
        "We express our sincere gratitude to our project guide and the faculty of the School of Computing and Data Science, "
        "Sai University, Chennai, for their continuous guidance, constructive feedback, and encouragement throughout this mini project. "
        "We also thank the open-source communities behind OpenCV, Ultralytics YOLOv8, Google MediaPipe, FastAPI, and Firebase for providing "
        "the foundational tools and pre-trained models that made this system possible."
    ),
    "[200–300 words: background, problem, objective, approach, implementation, major results, and conclusion. Avoid unsupported performance claims.]": (
        "Traditional workplace and classroom engagement monitoring systems rely either on manual supervision, intrusive screen-recording software, "
        "or eye-level webcams that require users to look directly into a camera. In real-world classrooms and offices, cameras are mounted in an "
        "elevated, wide-angle CCTV configuration where multiple people appear simultaneously from angled, side, or rear perspectives, and where "
        "storing continuous activity logs raises serious privacy concerns.\n\n"
        "SmartWork AI addresses these challenges by combining edge computer vision with a privacy-first, ephemeral reporting architecture. "
        "On the edge layer (Raspberry Pi 3B or live camera node), OpenCV YuNet and SFace perform multi-angle face detection and 128-D embedding "
        "recognition by employee name; Ultralytics YOLOv8n with ByteTrack tracks people, laptops, monitors, keyboards, and cell phones with persistent "
        "track IDs; YOLOv8n-Pose extracts upper-body keypoints to detect slouching and hand-near-ear phone calls; and MediaPipe FaceLandmarker "
        "evaluates speech activity (jawOpen) alongside depth-aware proximity clustering for interaction (chit-chat) detection.\n\n"
        "The central FastAPI backend authenticates administrators via Firebase Google Sign-In, provides a 5-angle Face Registration terminal (/kiosk) "
        "with closeness and center-oval validation, and streams real-time telemetry over WebSockets and MQTT to the Manager Dashboard (/dashboard) and "
        "Employee Directory (/directory). Crucially, only enrolled employee profiles and face embeddings are stored in SQLite; all session focus/not-focus "
        "durations and periodic visible-screen crops are held strictly in RAM and automatically emailed to the signed-in admin at session end before wiping local session state."
    ),
    "[Provide 4–6 project-relevant keywords.]": (
        "Computer Vision, CCTV Activity Monitoring, YOLOv8, ByteTrack, Face Recognition (YuNet & SFace), Privacy-First Edge AI"
    ),
    "[Explain the application domain, intended users, and why the problem matters.]": (
        "SmartWork AI targets academic laboratories, classrooms, and modern office environments where administrators, faculty, or team leads need "
        "an objective, real-time overview of workstation engagement without installing invasive monitoring software on personal laptops (BYOD). "
        "Because students and employees frequently bring their own devices, OS-level agent installation is often impractical. Non-intrusive, "
        "mounted CCTV-based visual analytics offers a scalable alternative—provided it respects user privacy by avoiding permanent surveillance logs."
    ),
    "[Clearly define the problem, current limitations, and desired improvement.]": (
        "Existing open-source monitoring prototypes suffer from three major limitations: (1) they assume a frontal, eye-level webcam view and fail "
        "when users face their monitors rather than the camera; (2) they lack persistent multi-person tracking in crowded scenes and confuse distant "
        "background bystanders with close-range interactions; and (3) they store per-user activity logs indefinitely in local databases, creating "
        "data-privacy risks. SmartWork AI solves these gaps with CCTV-calibrated multi-person pose/object fusion, depth-aware interaction detection, "
        "and ephemeral RAM-only session tracking with automated end-of-session email delivery."
    ),
    "[List 3–5 specific and measurable objectives.]": (
        "1. Detect and identify registered employees/students by name from elevated/angled CCTV views using YuNet + SFace paired with ByteTrack persistent ID memory.\n"
        "2. Classify per-person workstation activity (Screen-facing/Working, Speaking/Chit-Chat, Phone Usage/Audio Call, Looking Away/Slouching, and Idle/Absence) using YOLOv8n, YOLOv8n-Pose, and MediaPipe.\n"
        "3. Prevent background bystanders and low-confidence objects from causing false alerts via depth/width-ratio filtering and class-specific confidence thresholds.\n"
        "4. Enforce privacy-by-design by storing only face embeddings in SQLite while keeping session focus metrics and visible-screen snapshots strictly in RAM until emailed to the Firebase-authenticated admin."
    ),
    "[State what is included/excluded and relevant time, data, hardware, budget, or access constraints.]": (
        "Scope includes real-time multi-person CCTV video analysis, 5-angle face enrollment with closeness/oval checks, WebSocket/MQTT dashboard telemetry, "
        "dedicated Employee Directory, Firebase Google Sign-In, and automated end-of-session email reporting with periodic visible-screen crops. "
        "Exclusions: the system does not install keyloggers or OS agents on personal PCs, does not detect small items absent from COCO (such as pens), "
        "and cannot read monitor content if a display faces completely away from the CCTV camera. Hardware constraints include CPU-bound inference on a Raspberry Pi 3B."
    ),
    "[Summarize what your team designed, built, analyzed, or improved.]": (
        "We designed and implemented an end-to-end full-stack edge-to-cloud monitoring platform featuring: (a) a CCTV-native multi-person scene analyzer "
        "combining YOLOv8n ByteTrack, YOLOv8n-Pose, YuNet+SFace, and MediaPipe; (b) a 5-angle face registration terminal with closeness, oval-centering, "
        "and 52% duplicate-prevention checks; (c) Firebase Google Sign-In authentication; (d) an ephemeral RAM-only session engine with periodic monitor-crop "
        "snapshots; and (e) automated HTML + attachment email reporting via Brevo/Resend/SMTP."
    ),
    "[Summarize credible papers, standards, open-source solutions, or existing products with references.]": (
        "Prior open-source and academic solutions generally fall into three categories: (1) Face attendance systems using YOLOv8 + FaceNet + ByteTrack "
        "(e.g., akshaysanil/FaceRecognitionSystem; vijender04/Face-Attendance-System-using-YOLOv8-and-FaceNet), which log entry/exit timestamps to CSV; "
        "(2) Desk occupancy monitors using YOLO IoU heuristics (e.g., pgplarosa/Employee-Monitoring-Using-Object-Detection; riyanshibariyaa/OpenCV-Based-Real-time-Employee-Tracking-System); "
        "and (3) Ergonomic pose analyzers using YOLOv8-Pose (e.g., UmerCodez/YOLOv8-Pose-GUI) and safety monitors with phone detection (vikas-tikapur/Smart_Safety_Monitor)."
    ),
    "[Explain which unresolved or practical problem your project addresses.]": (
        "Existing projects address only a single aspect—either attendance, seat occupancy, or posture—in isolation, and store all logs permanently on disk. "
        "None integrate multi-person CCTV activity classification, persistent ByteTrack identity retention when faces turn away, depth-aware chit-chat detection, "
        "and zero-disk-retention session reporting directly to a Google-authenticated administrator."
    ),
    "[Describe required user functions or system behaviors. For non-software projects, describe functional capabilities.]": (
        "1. Admin Authentication: Google Sign-In via Firebase Authentication (/login).\n"
        "2. Face Enrollment (/kiosk): 5-angle capture with closeness (>=22% frame height), center-oval validation, and >=52% duplicate detection.\n"
        "3. Live CCTV Monitoring (/dashboard): Multi-person tracking, name-only bounding-box labels, object detection, and real-time donut/MQTT telemetry.\n"
        "4. Employee Directory (/directory): Searchable per-employee focus, chit-chat, away, and productivity breakdown.\n"
        "5. End Session & Email: Sends HTML report + visible-screen JPEG crops to the signed-in admin email and wipes RAM session state."
    ),
    "[Specify usability, reliability, latency, cost, privacy, safety, accessibility, or performance requirements as appropriate.]": (
        "• Privacy: Zero long-term storage of per-person focus/not-focus logs or screen images on disk.\n"
        "• Latency & Crowd Scaling: In-flight request guarding on the frontend, alternating-frame pose inference (320px), and ByteTrack identity caching "
        "(re-verifying SFace every 15 frames) to prevent lag with 5–10+ people.\n"
        "• Usability: Low-glare, emoji-free slate UI with unmirrored CCTV video alignment.\n"
        "• Cost: Built entirely on free/open-source models and free-tier Firebase + email APIs."
    ),
    "[Explain phases, workflow, milestone plan, and rationale for design choices.]": (
        "An iterative, milestone-driven methodology was followed: Phase 1 established the FastAPI backend, SQLite schema, and YuNet+SFace baseline; "
        "Phase 2 transitioned the CV pipeline from frontal webcam heuristics to mounted CCTV view with YOLOv8n ByteTrack, YOLOv8n-Pose, and depth-aware "
        "interaction logic; Phase 3 introduced ephemeral RAM-only session storage, periodic monitor-crop capture, Firebase Google Sign-In, and email reporting; "
        "Phase 4 focused on UI refinement, threshold tuning, and Raspberry Pi 3B edge deployment."
    ),
    "[Insert a clear labelled system block diagram or conceptual design. Explain each component and its interfaces.]": (
        "[Insert SmartWork AI System Architecture Diagram here]\n\n"
        "The architecture is divided into three layers: (1) Edge Device Layer (Raspberry Pi 3B + Mounted CCTV Camera running YuNet, SFace, YOLOv8n+ByteTrack, "
        "YOLOv8n-Pose, and MediaPipe); (2) Central System / FastAPI Backend handling /login (Firebase Auth), /kiosk (5-angle enrollment to SQLite), and the "
        "Ephemeral Session Store in RAM; and (3) Admin Web UI & Email Reporting streaming live updates over WebSockets/MQTT to /dashboard and /directory, "
        "and delivering end-of-session reports via Brevo/Resend/SMTP."
    ),
    "[Describe modules, process flow, inputs, outputs, and dependencies.]": (
        "• edge_device/face_engine.py (FaceEngine): Loads YuNet & SFace ONNX models; outputs bounding boxes, 5 landmarks, and 128-D embeddings.\n"
        "• edge_device/object_detector.py (WorkstationObjectDetector): Runs YOLOv8n ByteTrack (640px) and YOLOv8n-Pose (320px); outputs person_tracks, laptop_boxes, phone_boxes, and upper-body pose cues.\n"
        "• edge_device/activity_analyzer.py (ActivityAnalyzer): Fuses pose, object proximity, MediaPipe jawOpen, and GRU smoothing in analyze_frame() and analyze_cctv_scene().\n"
        "• server/database.py: Manages SQLite employees table and thread-safe in-memory session counters + screen snapshots.\n"
        "• server/api.py & server/email_service.py: Expose REST/WebSocket routes, verify Firebase tokens, and dispatch HTML + JPEG MIME emails."
    ),
    "[Include flowchart, algorithm, model, mathematical formulation, circuits, or pseudocode as relevant to the project.]": (
        "1. For each CCTV frame, detect faces (YuNet), track objects/persons (YOLOv8n + ByteTrack), and estimate poses (YOLOv8n-Pose).\n"
        "2. Reuse cached identity from track_identity_memory for known track_ids (refreshing SFace every 15 frames); match new faces via cosine similarity (>=0.45).\n"
        "3. Per tracked person: flag Phone Call/Distraction if a phone box overlaps (conf >= 0.12) or wrist is near ear (hand_near_ear) with 6-frame persistence; "
        "flag Speaking/Chit-Chat if MediaPipe jawOpen triggers; flag Looking Away (Slouching) if head_down without a nearby screen; otherwise Screen-facing if near a monitor/laptop (>=0.60) or Idle/Away.\n"
        "4. For pairs (i, j): trigger Interaction (Possible Chit-Chat) only if depth_ratio >= 0.55, width_ratio >= 0.55, |cx_i - cx_j| < min_w * 1.15, and |cy_i - cy_j| < max_h * 0.40."
    ),
    "[Justify chosen solution compared with reasonable alternatives.]": (
        "• Ephemeral RAM + Email vs. Disk Logging: Eliminates long-term surveillance data retention while giving admins an auditable session summary.\n"
        "• CCTV Monitor-Crop Snapshots vs. PC Agents: In a BYOD college/office, installing OS agents on personal laptops is infeasible; cropping visible monitors from CCTV is camera-only and non-invasive.\n"
        "• OpenCV YuNet/SFace + YOLOv8n vs. Heavy Server GPUs: Lightweight ONNX/nano models run on CPU and edge hardware without dedicated GPUs."
    ),
    "[State frameworks, version numbers, tools, devices, and setup steps.]": (
        "• OS & Hardware: Windows 11 development host; Raspberry Pi 3 Model B (Raspberry Pi OS Trixie arm64) with 5V GPIO cooling fan and USB/CCTV camera.\n"
        "• Backend & CV: Python 3.13, FastAPI (>=0.110.0), Uvicorn (>=0.28.0), OpenCV (5.0.0), Ultralytics YOLOv8 (8.4.216) with lap (0.5.14), MediaPipe (>=0.10.0), NumPy (>=1.24.0).\n"
        "• Auth & Reporting: Firebase Authentication (Google Sign-In), Brevo / Resend / SMTP REST APIs, Jinja2 templates, WebSockets."
    ),
    "[Explain what was implemented and how major components interact. Include screenshots or photographs where appropriate.]": (
        "All core modules were implemented and integrated: /login performs Firebase Google Sign-In and sets HTTP-only session cookies; /kiosk enforces "
        "closeness and center-oval geometry before storing 128-D SFace embeddings in SQLite; /dashboard streams frames via an in-flight-guarded loop to "
        "/api/kiosk/process-frame, drawing unmirrored CCTV bounding boxes with employee names; /directory displays searchable per-employee metrics; and "
        "/api/session/end emails the HTML report + up to 6 periodic visible-screen JPEG crops before resetting RAM."
    ),
    "[Describe integration points, interfaces, APIs, prototypes, or component assembly, as relevant.]": (
        "Key integration interfaces include: REST endpoints (/api/auth/firebase-login, /api/kiosk/register-face, /api/kiosk/process-frame, /api/session/end, "
        "/api/stats/summary), WebSocket broadcast channel (/ws), MQTT telemetry publisher (smartwork/telemetry), Google Identity Toolkit token verification API, "
        "and Brevo/Resend HTTP email APIs."
    ),
    "[Provide clear steps to install, build, run, or demonstrate the project. Cite repository or documentation links where relevant.]": (
        "1. Install dependencies: pip install -r requirements.txt (plus lap for ByteTrack).\n"
        "2. Configure .env with FIREBASE_WEB_API_KEY, FIREBASE_AUTH_DOMAIN, FIREBASE_PROJECT_ID, and BREVO_API_KEY/RESEND_API_KEY.\n"
        "3. Start the server: python run_server.py and open http://localhost:8000.\n"
        "4. Sign in with Google, enroll faces at /kiosk, monitor in CCTV mode at /dashboard, view /directory, and click End Session & Email.\n"
        "5. For Raspberry Pi edge deployment, flash Raspberry Pi OS, run edge_device/setup_edge_pi.sh, and launch embedded_node.py."
    ),
    "[Describe test environment, realistic test inputs, metrics, acceptance criteria, and validation procedure.]": (
        "Testing was performed on the Windows 11 host using automated Python verification scripts and live webcam/CCTV camera feeds. "
        "Validation covered: (1) CCTV mode side/back person + monitor classification; (2) depth-aware foreground vs. background bystander separation; "
        "(3) ByteTrack persistent identity retention across occluded frames; (4) YOLOv8-Pose hand_near_ear phone call detection + 6-frame persistence; "
        "(5) MediaPipe speech detection in CCTV mode; and (6) ephemeral RAM session tracking + MIME snapshot email generation with zero disk rows in activity_logs."
    ),
    "[Interpret observed outcomes, discuss trade-offs, and compare with a baseline or objective where feasible. Do not invent metrics.]": (
        "All automated unit/integration checks passed after the final edits. Raising the laptop/monitor confidence threshold to 0.60 eliminated false "
        "detections on printed cardboard boxes, while adding depth_ratio >= 0.55 and width_ratio >= 0.55 prevented background people from triggering "
        "false chit-chat alerts. In-flight request guarding and 15-frame SFace refresh caching eliminated browser request pile-up in multi-person scenes."
    ),
    "[Discuss known failures, reliability, security, privacy, sustainability, safety, fairness, or compliance issues, as applicable.]": (
        "• Screen Visibility Limitation: From a mounted CCTV angle, screens facing completely away from the camera cannot be read via monitor crops.\n"
        "• Gaming vs. Work Ambiguity: Physical posture during PC gaming and coding is identical; visible-screen crops mitigate this only when screens face the camera.\n"
        "• Biometric & Email Constraints: SFace 128-D embeddings have a narrower margin than 512-D ArcFace models; Resend's free sandbox restricts recipients "
        "unless a domain is verified (mitigated via Brevo/SMTP support). Privacy is protected by keeping zero focus history on disk."
    ),
    "[State objective-wise achievements, most important results, and practical significance.]": (
        "SmartWork AI successfully achieved all project objectives: transforming a frontal webcam prototype into a mounted-CCTV multi-person activity "
        "monitor with ByteTrack identity persistence, YOLOv8n-Pose posture/phone-call detection, depth-aware chit-chat filtering, Firebase Google Sign-In, "
        "and privacy-first ephemeral RAM reporting with automated end-of-session email delivery."
    ),
    "[List realistic next steps, prioritized by value and feasibility.]": (
        "1. Upgrade SFace (128-D) to InsightFace/ArcFace (512-D) with quality/blur gates for higher-accuracy classroom recognition.\n"
        "2. Wire COCO class 73 ('book') in ActivityAnalyzer to support 'Studying / Reading' classification alongside screen-facing work.\n"
        "3. Add optional RTSP IP-camera stream ingestion directly in the backend for multi-camera enterprise deployments.\n"
        "4. Configure a custom verified domain for production email delivery across arbitrary organization accounts."
    ),
    "[Use one consistent recognized referencing style as required by the department (e.g., IEEE). Cite all papers, code, datasets, figures, and tools used.]": (
        "References are formatted in IEEE style below:"
    ),
    "[1] Author(s), “Title,” Source, year.[2] Author(s), “Title,” Source, year.": (
        "[1] G. Jocher, A. Chaurasia, and J. Qiu, “Ultralytics YOLOv8,” GitHub repository, 2023.\n"
        "[2] Y. Zhang et al., “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” in Proc. ECCV, 2022.\n"
        "[3] OpenCV Zoo, “YuNet Face Detection and SFace Face Recognition Models,” OpenCV, 2023.\n"
        "[4] C. Lugaresi et al., “MediaPipe: A Framework for Building Perception Pipelines,” arXiv:1906.08172, 2019.\n"
        "[5] S. Ramírez, “FastAPI: Modern, High-Performance Python Web Framework,” 2024."
    ),
}

for p in doc.paragraphs:
    txt = p.text.strip()
    if txt in REPLACEMENTS:
        p.text = REPLACEMENTS[txt]
    elif "[Project Title]" in p.text:
        p.text = p.text.replace("[Project Title]", PROJECT_TITLE)

# Fill Table 2: Comparative Analysis
if len(doc.tables) > 2:
    t2 = doc.tables[2]
    comp_rows = [
        ["FaceRecognitionSystem (YOLOv8 + FaceNet)", "YOLOv8 + FaceNet + ByteTrack", "Persistent multi-face tracking", "Attendance/CSV only; no activity or privacy wipe"],
        ["Employee-Monitoring-Using-Object-Detection", "YOLOv4 + IoU seat occupancy", "Works from overhead CCTV", "Only checks seat presence; no pose, phone, or chit-chat"],
        ["YOLOv8-Pose-GUI / Smart_Safety_Monitor", "YOLOv8-Pose / YOLOv8 phone + snapshots", "Posture & phone violation capture", "No face ID, no web dashboard, local disk storage"],
        ["SmartWork AI (Proposed)", "YuNet+SFace, YOLOv8n+ByteTrack, Pose, MediaPipe", "Full CCTV multi-person + ephemeral RAM + email", "Cannot read monitors facing away from CCTV"],
    ]
    for idx, vals in enumerate(comp_rows, start=1):
        if idx < len(t2.rows):
            for c_i, val in enumerate(vals):
                t2.rows[idx].cells[c_i].text = val
        else:
            row = t2.add_row()
            for c_i, val in enumerate(vals):
                row.cells[c_i].text = val

# Fill Table 3: Resources and Tools
if len(doc.tables) > 3:
    t3 = doc.tables[3]
    res_rows = [
        ["Hardware", "Laptop/PC (Windows 11), Raspberry Pi 3 Model B (5V fan), USB/CCTV Camera", "Runs central FastAPI server and edge CV node"],
        ["Software / Tools", "Python 3.13, FastAPI, OpenCV 5.0, Ultralytics YOLOv8.4, MediaPipe, Firebase Auth, Brevo/Resend", "Real-time CV inference, web dashboard, auth & email"],
        ["Data / Materials", "Pre-trained ONNX/PT models (YuNet, SFace, YOLOv8n, YOLOv8n-Pose, FaceLandmarker) + live enrolled faces", "Zero external dataset storage; local SQLite for faces only"],
    ]
    for idx, vals in enumerate(res_rows, start=1):
        if idx < len(t3.rows):
            for c_i, val in enumerate(vals):
                t3.rows[idx].cells[c_i].text = val

# Fill Table 4: Results / Verification
if len(doc.tables) > 4:
    t4 = doc.tables[4]
    test_rows = [
        ["CCTV Side/Back Working Detection", "Screen-facing (Working) without frontal face", "Classified as Screen-facing (Working)", "Pass"],
        ["Depth-Aware Interaction Filter", "Foreground + background person -> 0 interactions", "0 false interactions; same-depth pair -> 1", "Pass"],
        ["ByteTrack Identity Memory", "Retain employee name when face disappears", "Track ID #7 retained 'Rahul' across frames", "Pass"],
        ["Pose Hand-Near-Ear Phone Detection", "Phone Call / Audio + 6-frame persistence", "Detected & held across occlusion frame", "Pass"],
        ["Ephemeral RAM & Snapshot Email", "0 rows in disk activity_logs; MIME JPG built", "0 disk rows; snapshot cropped & reset cleanly", "Pass"],
    ]
    for idx, vals in enumerate(test_rows, start=1):
        if idx < len(t4.rows):
            for c_i, val in enumerate(vals):
                t4.rows[idx].cells[c_i].text = val
        else:
            row = t4.add_row()
            for c_i, val in enumerate(vals):
                row.cells[c_i].text = val

# Fill Table 6: Appendix B Submission Information
if len(doc.tables) > 6:
    t6 = doc.tables[6]
    sub_rows = [
        ["Project repository", "Local workspace: D:\\MINIPROJECT (SmartWork AI)"],
        ["Demonstration", "Run 'python run_server.py' -> http://localhost:8000 (Google Sign-In, /kiosk, /dashboard, /directory)"],
        ["Supporting material", "Source code (edge_device/, server/), ONNX/PT models (models/), architecture diagram, .env.example"],
        ["Guide approval", "[Pending Faculty Guide Review]"],
    ]
    for idx, vals in enumerate(sub_rows, start=1):
        if idx < len(t6.rows):
            for c_i, val in enumerate(vals):
                t6.rows[idx].cells[c_i].text = val

doc.save("report.docx")
print("Successfully filled report.docx!")
