# SmartWork AI — Workstation Activity & Face Recognition System

**SmartWork AI** is an AI-powered workstation monitoring and employee engagement system with local **SQLite** database storage and edge computer vision.

---

## 📌 Pipeline Flow

```
                      [ 🔐 Login as Admin ]
                                │
               ┌────────────────┴────────────────┐
               ▼                                 ▼
       [ 🖥️ Kiosk View ]                [ 💻 Laptop View ]
               │                                 │
     1. Add faces + Name + Role                  │
        (Face Registration with SFace)           │
               │                                 │
     2. Live Computer Vision                     │
        • Face detection & ID (YuNet + SFace)    │
        • Chit-chat & focus detection            │
               │                                 │
               └──────── Telemetry Stream ───────┘
                                │
                                ▼
               • Real-time Name & Role
               • "Who is Chit-Chatting & Who is Not"
               • Screen Engagement Hours
               • SQLite Audit Leaderboard
```

---

## 🗂️ Project Directory Structure

```
D:\MINIPROJECT\
├── models\
│   ├── face_detection_yunet_2023mar.onnx    # YuNet face detector
│   └── face_recognition_sface_2021dec.onnx   # SFace face recognition
├── edge_device\
│   ├── face_engine.py                        # YuNet + SFace embedding extraction & matching
│   ├── activity_analyzer.py                  # Head pose, multi-person detector & GRU sequence model
│   ├── embedded_node.py                      # Main embedded loop for Raspberry Pi / Edge SBC
│   └── setup_edge_pi.sh                      # Shell script & systemd service installer for Pi
├── server\
│   ├── database.py                           # SQLite database (admins, employees, activity_logs)
│   ├── api.py                                # FastAPI backend with Auth, Kiosk & Laptop routes
│   ├── smartwork.db                          # Primary SQLite database
│   ├── templates\
│   │   ├── login.html                        # Admin login interface
│   │   ├── home.html                         # View selector (Kiosk vs. Laptop)
│   │   ├── kiosk.html                        # Kiosk face registration & live CV terminal
│   │   └── index.html                        # Laptop view (Manager command center)
│   └── static\
│       ├── css\style.css                     # Glassmorphic dark theme
│       └── js\
│           ├── kiosk.js                      # Webcam capture, face enrollment & live CV HUD
│           └── dashboard.js                  # Donut chart, leaderboard & WebSocket telemetry
├── run_server.py                             # Launcher for Central Server & Dashboard
├── run_edge_simulation.py                    # Multi-node edge simulator for testing
└── requirements.txt                          # Python dependencies
```

---

## 🚀 Quickstart Guide

### 1. Start the Server
```bash
python run_server.py
```
Open your browser and navigate to:
👉 **`http://localhost:8000`**

### 2. Login as Admin
* **Username:** `admin`
* **Password:** `admin123`

### 3. Choose Your View:

#### 🖥️ Kiosk View (`http://localhost:8000/kiosk`)
* **Face Registration:**
  1. Position your face in the webcam circle.
  2. Enter **Full Name**, **Role**, and **Workstation**.
  3. Click **"📸 Capture & Register Face"**.
  4. The model extracts the 128-D SFace embedding and stores it directly into **SQLite**.
* **Live CV Monitoring:**
  1. Click **"▶️ Start Live CV Monitoring"**.
  2. The AI model detects your face, recognizes your name and role, and tracks if you are **Screen-facing (Working)**, **Looking Away**, or **Chit-Chatting with a colleague**.
  3. Automatically sends telemetry packets to the Laptop View every 1.5 seconds.

#### 💻 Laptop View (`http://localhost:8000/dashboard`)
* View real-time telemetry from all workstations:
  * **Who is Chit-Chatting & Who is Not**
  * Current active employee **Name & Role**
  * Total Screen-Facing vs. Idle vs. Chit-Chat vs. Absence hours
  * Daily activity distribution donut chart
  * Searchable employee productivity directory
