"""
SmartWork AI - Edge Multi-Node Simulator & Real-Time Test Runner
Runs synthetic or webcam edge nodes that transmit real-time telemetry to the dashboard.
"""

import sys
import os
import time
import json
import random
import argparse
import requests
import paho.mqtt.client as mqtt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

SIMULATED_NODES = [
    {
        "node_id": "pi-node-01",
        "workstation_id": "WS-01",
        "emp_id": "EMP001",
        "name": "Alex Rivera",
        "behaviors": [
            ("Screen-facing (Working)", 0.97, 8),
            ("Looking Away (Not Engaged)", 0.88, 3),
            ("Screen-facing (Working)", 0.98, 10),
            ("Possible Interaction (Dialogue)", 0.92, 4),
        ]
    },
    {
        "node_id": "pi-node-02",
        "workstation_id": "WS-02",
        "emp_id": "EMP002",
        "name": "Sarah Chen",
        "behaviors": [
            ("Screen-facing (Working)", 0.96, 6),
            ("Possible Interaction (Dialogue)", 0.91, 10),
            ("Looking Away (Not Engaged)", 0.85, 4),
        ]
    },
    {
        "node_id": "pi-node-03",
        "workstation_id": "WS-03",
        "emp_id": "EMP003",
        "name": "Marcus Brody",
        "behaviors": [
            ("Looking Away (Not Engaged)", 0.89, 7),
            ("Screen-facing (Working)", 0.94, 5),
            ("Possible Interaction (Dialogue)", 0.88, 6),
        ]
    },
    {
        "node_id": "pi-node-04",
        "workstation_id": "WS-04",
        "emp_id": "EMP004",
        "name": "Elena Rostova",
        "behaviors": [
            ("Workstation Absence (Away)", 0.95, 12),
            ("Screen-facing (Working)", 0.97, 6),
        ]
    }
]

def run_simulation(server_url: str = "http://localhost:8000", interval: float = 2.0):
    server_url = server_url.rstrip("/")
    print("=================================================================")
    print("   📡 SmartWork AI: Multi-Workstation Edge Node Telemetry Active ")
    print("=================================================================")
    print(f"Target Server: {server_url}/api/telemetry")
    print("Simulating active Raspberry Pi edge units (WS-01, WS-02, WS-03, WS-04)...")
    print("Press Ctrl+C to stop.\n")

    node_states = {
        n["node_id"]: {
            "behavior_idx": 0,
            "step_count": 0,
            "durations": {
                "Screen-facing (Working)": 3600.0 * random.uniform(2.0, 4.5),
                "Looking Away (Not Engaged)": 3600.0 * random.uniform(0.5, 1.5),
                "Possible Interaction (Dialogue)": 3600.0 * random.uniform(0.3, 1.0),
                "Workstation Absence (Away)": 3600.0 * random.uniform(1.0, 2.5)
            }
        }
        for n in SIMULATED_NODES
    }

    try:
        while True:
            for node in SIMULATED_NODES:
                nid = node["node_id"]
                st = node_states[nid]
                behaviors = node["behaviors"]

                curr_behavior, conf, steps_limit = behaviors[st["behavior_idx"]]
                st["step_count"] += 1

                # Transition to next behavior if duration completed
                if st["step_count"] >= steps_limit:
                    st["behavior_idx"] = (st["behavior_idx"] + 1) % len(behaviors)
                    st["step_count"] = 0
                    curr_behavior, conf, _ = behaviors[st["behavior_idx"]]

                # Add interval to durations
                st["durations"][curr_behavior] += interval
                total_time = sum(st["durations"].values())
                pcts = {k: round(v / total_time * 100.0, 1) for k, v in st["durations"].items()}

                # Telemetry payload
                payload = {
                    "node_id": nid,
                    "workstation_id": node["workstation_id"],
                    "emp_id": node["emp_id"],
                    "activity_state": curr_behavior,
                    "confidence": conf + random.uniform(-0.02, 0.02),
                    "duration_stats": {k: round(v, 1) for k, v in st["durations"].items()},
                    "percentages": pcts,
                    "total_tracked_seconds": round(total_time, 1),
                    "head_pose": {
                        "yaw": round(random.uniform(-15, 15), 1),
                        "pitch": round(random.uniform(-10, 10), 1),
                        "roll": round(random.uniform(-5, 5), 1)
                    },
                    "timestamp": time.time()
                }

                try:
                    resp = requests.post(f"{server_url}/api/telemetry", json=payload, timeout=1.0)
                    if resp.status_code == 200:
                        print(f"[{nid} -> {node['workstation_id']}] {node['emp_id']} ({node['name']}): {curr_behavior} ({payload['confidence']:.2f})")
                except Exception as ex:
                    print(f"[{nid}] Telemetry send failed: {ex}")

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\n[SIMULATOR] Simulation stopped by user.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-url", default="http://localhost:8000", help="Central Station URL")
    parser.add_argument("--interval", type=float, default=2.0, help="Transmission interval in seconds")
    args = parser.parse_args()
    run_simulation(args.server_url, args.interval)
