"""
SmartWork AI - MQTT Telemetry Service
Handles:
  - Connecting to MQTT Broker (cloud or local)
  - Publishing edge telemetry from Kiosk / Workstation nodes
  - Subscribing to telemetry topics and auto-logging to SQLite
  - Broadcasting live packets to Laptop Dashboard WebSockets
"""

import os
import json
import time
import asyncio
import threading
from typing import Optional, Callable, Dict
import paho.mqtt.client as mqtt

from server.database import log_telemetry_packet

MQTT_BROKER = os.getenv("MQTT_BROKER", "broker.emqx.io")
MQTT_PORT = int(os.getenv("MQTT_PORT", 1883))
MQTT_TOPIC_TELEMETRY = os.getenv("MQTT_TOPIC_TELEMETRY", "smartwork/telemetry")
MQTT_TOPIC_OVERLAY = os.getenv("MQTT_TOPIC_OVERLAY", "smartwork/overlay")
MQTT_TOPIC_CCTV_RESPONSE = os.getenv("MQTT_TOPIC_CCTV_RESPONSE", "smartwork/cctv/response")

class MQTTTelemetryService:
    def __init__(self, broker: str = MQTT_BROKER, port: int = MQTT_PORT):
        self.broker = broker
        self.port = port
        self.client: Optional[mqtt.Client] = None
        self.is_connected = False
        self.on_telemetry_callback: Optional[Callable] = None
        self.on_overlay_callback: Optional[Callable] = None
        self.event_loop: Optional[asyncio.AbstractEventLoop] = None
        self._cctv_lock = threading.Lock()
        self._cctv_waiters: Dict[str, threading.Event] = {}
        self._cctv_results: Dict[str, dict] = {}

    def start(
        self,
        event_loop: Optional[asyncio.AbstractEventLoop] = None,
        on_telemetry_callback: Optional[Callable] = None,
        on_overlay_callback: Optional[Callable] = None,
    ):
        """Starts the MQTT client in a background daemon thread."""
        self.event_loop = event_loop
        self.on_telemetry_callback = on_telemetry_callback
        self.on_overlay_callback = on_overlay_callback

        client_id = f"smartwork-server-{int(time.time() * 1000) % 100000}"
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self.client.on_disconnect = self._on_disconnect

        def connect_worker():
            while True:
                try:
                    print(f"[MQTT] Connecting to broker at {self.broker}:{self.port}...")
                    self.client.connect(self.broker, self.port, keepalive=60)
                    self.client.loop_forever()
                except Exception as e:
                    print(f"[MQTT ERROR] Could not connect to {self.broker}: {e}")
                    self.is_connected = False
                time.sleep(5.0)

        thread = threading.Thread(target=connect_worker, daemon=True)
        thread.start()

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        if rc == 0 or getattr(rc, 'value', None) == 0:
            self.is_connected = True
            print(f"[MQTT] Connected successfully to {self.broker}! Subscribing to '{MQTT_TOPIC_TELEMETRY}'...")
            client.subscribe(MQTT_TOPIC_TELEMETRY)
            client.subscribe("smartwork/workstations/+/telemetry")
            client.subscribe(MQTT_TOPIC_OVERLAY)
            client.subscribe(MQTT_TOPIC_CCTV_RESPONSE)
        else:
            print(f"[MQTT] Connect returned result: {rc}")

    def _on_disconnect(self, client, userdata, flags, rc, properties=None):
        self.is_connected = False
        print("[MQTT] Disconnected from broker. Will auto-reconnect...")

    def _dispatch_async_callback(self, callback: Optional[Callable], data: dict):
        if not callback:
            return
        if self.event_loop and self.event_loop.is_running():
            asyncio.run_coroutine_threadsafe(callback(data), self.event_loop)
        else:
            try:
                callback(data)
            except Exception:
                pass

    def _on_message(self, client, userdata, message):
        """Processes incoming MQTT telemetry and overlay packets."""
        try:
            payload_str = message.payload.decode("utf-8")
            data = json.loads(payload_str)
            if message.topic == MQTT_TOPIC_CCTV_RESPONSE:
                req_id = str(data.get("request_id") or "")
                if req_id:
                    with self._cctv_lock:
                        ev = self._cctv_waiters.get(req_id)
                        if ev is not None:
                            self._cctv_results[req_id] = data
                            ev.set()
                return
            if message.topic == MQTT_TOPIC_OVERLAY:
                self._dispatch_async_callback(self.on_overlay_callback, data)
                return
            if data.get("_from_server"):
                return
            data["topic"] = message.topic

            # 1. Log to SQLite
            log_telemetry_packet(data)

            # 2. Invoke callback to update server cache & broadcast to WebSockets
            self._dispatch_async_callback(self.on_telemetry_callback, data)
        except Exception as e:
            print(f"[MQTT] Error processing message: {e}")

    def create_cctv_waiter(self, request_id: str) -> threading.Event:
        """Registers an event to receive a Pi CCTV inference response via MQTT."""
        ev = threading.Event()
        with self._cctv_lock:
            self._cctv_waiters[request_id] = ev
        return ev

    def wait_cctv_response(self, request_id: str, timeout: float = 6.0) -> Optional[dict]:
        """Waits for the correlated CCTV inference response over MQTT."""
        with self._cctv_lock:
            ev = self._cctv_waiters.get(request_id)
        if ev is None:
            return None
        try:
            if not ev.wait(timeout=timeout):
                return None
            with self._cctv_lock:
                return self._cctv_results.get(request_id)
        finally:
            self.clear_cctv_waiter(request_id)

    def clear_cctv_waiter(self, request_id: str):
        """Removes waiter/result entries for a completed or aborted CCTV request."""
        with self._cctv_lock:
            self._cctv_waiters.pop(request_id, None)
            self._cctv_results.pop(request_id, None)

    def publish_telemetry(self, payload: dict, topic: str = MQTT_TOPIC_TELEMETRY):
        """Publishes a telemetry packet to the MQTT broker."""
        if self.client and self.is_connected:
            try:
                msg = json.dumps(payload)
                self.client.publish(topic, msg, qos=0)
            except Exception as e:
                print(f"[MQTT] Publish error: {e}")
        else:
            # Fallback if temporarily disconnected
            pass

# Global singleton
mqtt_service = MQTTTelemetryService()
