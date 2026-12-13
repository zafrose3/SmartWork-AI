// SmartWork AI - Live Dashboard Controller & Integrated CV Hub

let donutChart = null;
let currentLeaderboardData = [];
let dashVideo = null;
let dashCanvas = null;
let dashCtx = null;
let isDashCVActive = false;
let dashCVInterval = null;
let isDashFrameInFlight = false;
let dashStream = null;
let isEdgeStreamMode = false;
let isWebRTCStreamMode = false;
let edgePeerConnection = null;

function stopEdgeWebRTC() {
    if (edgePeerConnection) {
        try {
            edgePeerConnection.ontrack = null;
            edgePeerConnection.close();
        } catch (_) {}
        edgePeerConnection = null;
    }
    if (dashVideo && dashVideo.srcObject && dashVideo.srcObject !== dashStream) {
        try {
            dashVideo.srcObject.getTracks().forEach(t => t.stop());
        } catch (_) {}
        dashVideo.srcObject = null;
    }
    isWebRTCStreamMode = false;
}

async function startEdgeWebRTC(nodeId, whepUrl) {
    if (!dashVideo) dashVideo = document.getElementById('dash-video');
    if (!dashCanvas) dashCanvas = document.getElementById('dash-canvas');
    if (dashCanvas && !dashCtx) dashCtx = dashCanvas.getContext('2d');
    if (!dashVideo) return false;

    stopEdgeWebRTC();
    const edgeImg = document.getElementById('dash-edge-feed');
    const placeholder = document.getElementById('dash-cam-placeholder');
    const statusEl = document.getElementById('dash-cam-status');
    const dotEl = document.getElementById('dash-cam-dot');
    const mqttBadge = document.getElementById('dash-mqtt-hud');
    const btn = document.getElementById('dash-btn-cv');
    const headerBtn = document.getElementById('header-btn-cv');

    const pc = new RTCPeerConnection({ iceServers: [] });
    edgePeerConnection = pc;
    pc.addTransceiver('video', { direction: 'recvonly' });

    pc.ontrack = (event) => {
        const stream = (event.streams && event.streams[0]) ? event.streams[0] : new MediaStream([event.track]);
        if (edgeImg) {
            edgeImg.src = '';
            edgeImg.style.display = 'none';
        }
        dashVideo.style.transform = 'none';
        dashVideo.style.display = 'block';
        dashVideo.srcObject = stream;
        if (dashCanvas) dashCanvas.style.display = 'block';

        const syncSize = () => {
            if (dashCanvas && dashVideo.videoWidth > 0) {
                dashCanvas.width = dashVideo.videoWidth;
                dashCanvas.height = dashVideo.videoHeight;
            }
        };
        dashVideo.onloadedmetadata = syncSize;
        dashVideo.onresize = syncSize;
        syncSize();

        if (placeholder) placeholder.classList.add('hidden');
        if (statusEl) statusEl.textContent = `Pi WebRTC Live (${nodeId || 'pi-node-01'})`;
        if (dotEl) dotEl.style.background = '#10b981';
        if (mqttBadge) mqttBadge.style.display = 'inline-flex';
        if (btn) {
            btn.textContent = 'Stop Live CV Monitoring';
            btn.classList.add('active');
        }
        if (headerBtn) headerBtn.textContent = 'Stop';
        isEdgeStreamMode = true;
        isWebRTCStreamMode = true;
        isDashCVActive = true;
    };

    try {
        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);

        await new Promise((resolve) => {
            if (pc.iceGatheringState === 'complete') {
                resolve();
                return;
            }
            const timer = setTimeout(resolve, 600);
            pc.onicegatheringstatechange = () => {
                if (pc.iceGatheringState === 'complete') {
                    clearTimeout(timer);
                    resolve();
                }
            };
        });

        const resp = await fetch(whepUrl || '/api/edge/whep', {
            method: 'POST',
            headers: { 'Content-Type': 'application/sdp' },
            body: pc.localDescription.sdp
        });
        if (!resp.ok) {
            stopEdgeWebRTC();
            return false;
        }
        const answerSdp = await resp.text();
        await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp });
        return true;
    } catch (err) {
        console.warn('WebRTC attach failed, falling back to MJPEG:', err);
        stopEdgeWebRTC();
        return false;
    }
}

function drawEdgeOverlay(overlay) {
    if (!isWebRTCStreamMode || !overlay) return;
    if (!dashCanvas) dashCanvas = document.getElementById('dash-canvas');
    if (!dashVideo) dashVideo = document.getElementById('dash-video');
    if (!dashCanvas) return;
    if (!dashCtx) dashCtx = dashCanvas.getContext('2d');

    const srcW = Number(overlay.frame_width) || 640;
    const srcH = Number(overlay.frame_height) || 480;
    const targetW = (dashVideo && dashVideo.videoWidth > 0) ? dashVideo.videoWidth : srcW;
    const targetH = (dashVideo && dashVideo.videoHeight > 0) ? dashVideo.videoHeight : srcH;
    if (dashCanvas.width !== targetW || dashCanvas.height !== targetH) {
        dashCanvas.width = targetW;
        dashCanvas.height = targetH;
    }

    const sx = dashCanvas.width / srcW;
    const sy = dashCanvas.height / srcH;
    dashCtx.clearRect(0, 0, dashCanvas.width, dashCanvas.height);

    const objects = overlay.objects || [];
    objects.forEach((obj) => {
        if (!obj.box || obj.box.length < 4) return;
        const [ox, oy, ow, oh] = obj.box;
        const isPhone = obj.label === 'cell phone';
        const oColor = isPhone ? '#ef4444' : '#f59e0b';
        dashCtx.save();
        dashCtx.strokeStyle = oColor;
        dashCtx.lineWidth = 2;
        dashCtx.strokeRect(ox * sx, oy * sy, ow * sx, oh * sy);
        dashCtx.font = 'bold 12px Inter, sans-serif';
        dashCtx.fillStyle = oColor;
        dashCtx.fillText(`${obj.label} ${(Number(obj.confidence || 0) * 100).toFixed(0)}%`, ox * sx, Math.max(14, oy * sy - 5));
        dashCtx.restore();
    });

    const colorHex = overlay.color_hex || getActivityColor(overlay.activity_state || '');
    const displayName = overlay.display_name || 'Unknown';
    const actState = overlay.activity_state || 'Monitoring';
    const faces = overlay.faces || [];
    const personBoxes = overlay.person_boxes || [];

    if (faces.length > 0) {
        faces.forEach((f, idx) => {
            if (!f.bbox || f.bbox.length < 4) return;
            const [bx, by, bw, bh] = f.bbox;
            const x = bx * sx;
            const y = by * sy;
            const w = bw * sx;
            const h = bh * sy;
            const label = idx === 0 ? `${displayName} • ${actState}` : 'Colleague';

            dashCtx.save();
            dashCtx.strokeStyle = colorHex;
            dashCtx.lineWidth = 3;
            dashCtx.strokeRect(x, y, w, h);

            dashCtx.font = 'bold 12px Inter, sans-serif';
            const tw = dashCtx.measureText(label).width;
            const pillY = Math.max(0, y - 22);
            dashCtx.fillStyle = colorHex;
            dashCtx.fillRect(x, pillY, tw + 12, 22);
            dashCtx.fillStyle = '#ffffff';
            dashCtx.fillText(label, x + 6, pillY + 15);
            dashCtx.restore();
        });
    } else if (personBoxes.length > 0 && displayName !== 'Unknown') {
        const [px, py, pw, ph] = personBoxes[0];
        const x = px * sx;
        const y = py * sy;
        const w = pw * sx;
        const h = ph * sy;
        const label = `${displayName} • ${actState}`;

        dashCtx.save();
        dashCtx.strokeStyle = colorHex;
        dashCtx.lineWidth = 2.5;
        dashCtx.setLineDash([6, 4]);
        dashCtx.strokeRect(x, y, w, h);
        dashCtx.setLineDash([]);

        dashCtx.font = 'bold 12px Inter, sans-serif';
        const tw = dashCtx.measureText(label).width;
        const pillY = Math.max(0, y - 22);
        dashCtx.fillStyle = colorHex;
        dashCtx.fillRect(x, pillY, tw + 12, 22);
        dashCtx.fillStyle = '#ffffff';
        dashCtx.fillText(label, x + 6, pillY + 15);
        dashCtx.restore();
    }

    setDashHudState(actState, colorHex);
}

function getActivityColor(state) {
    if (!state) return '#64748b';
    if (state.includes('Screen-facing')) return '#10b981';
    if (state.includes('Doomscrolling') || state.includes('Phone') || state.includes('Audio')) return '#ef4444';
    if (state.includes('Dialogue') || state.includes('Conversing') || state.includes('Chit-Chat') || state.includes('Interaction')) return '#ec4899';
    if (state.includes('Looking Away') || state.includes('Smiling') || state.includes('Distracted')) return '#f59e0b';
    return '#64748b';
}

function setDashHudState(actState, colorHex) {
    const stateEl = document.getElementById('dash-hud-state');
    const stateBox = document.getElementById('dash-hud-state-box');
    const color = colorHex || getActivityColor(actState);
    if (stateEl) stateEl.innerHTML = `<span style="font-weight: 700;">${actState}</span>`;
    if (stateBox) stateBox.style.borderColor = color;
}

function attachEdgeFeed(nodeId, streamUrl) {
    const edgeImg = document.getElementById('dash-edge-feed');
    const placeholder = document.getElementById('dash-cam-placeholder');
    const statusEl = document.getElementById('dash-cam-status');
    const dotEl = document.getElementById('dash-cam-dot');
    const mqttBadge = document.getElementById('dash-mqtt-hud');
    const btn = document.getElementById('dash-btn-cv');
    const headerBtn = document.getElementById('header-btn-cv');

    if (!edgeImg) return false;
    if (dashVideo) dashVideo.style.display = 'none';
    if (dashCanvas) dashCanvas.style.display = 'none';
    const baseStream = streamUrl || '/api/edge/video_feed';
    edgeImg.src = `${baseStream}?t=${Date.now()}`;
    edgeImg.style.display = 'block';
    if (placeholder) placeholder.classList.add('hidden');
    if (statusEl) statusEl.textContent = `Pi Edge Live (${nodeId || 'pi-node-01'})`;
    if (dotEl) dotEl.style.background = '#10b981';
    if (mqttBadge) mqttBadge.style.display = 'inline-flex';
    if (btn) {
        btn.textContent = 'Stop Live CV Monitoring';
        btn.classList.add('active');
    }
    if (headerBtn) headerBtn.textContent = 'Stop';
    isEdgeStreamMode = true;
    isDashCVActive = true;
    return true;
}

function detachEdgeFeed() {
    stopEdgeWebRTC();
    const edgeImg = document.getElementById('dash-edge-feed');
    const statusEl = document.getElementById('dash-cam-status');
    const dotEl = document.getElementById('dash-cam-dot');
    const stateEl = document.getElementById('dash-hud-state');
    if (edgeImg) {
        edgeImg.src = '';
        edgeImg.style.display = 'none';
    }
    if (dashVideo) dashVideo.style.display = '';
    if (dashCanvas) dashCanvas.style.display = '';
    if (dashCtx && dashCanvas) dashCtx.clearRect(0, 0, dashCanvas.width, dashCanvas.height);
    if (statusEl) statusEl.textContent = 'Camera Standby';
    if (dotEl) dotEl.style.background = '#94a3b8';
    if (stateEl) stateEl.textContent = 'Workstation Standby';
    isEdgeStreamMode = false;
}

async function checkEdgeFeedAndAttach() {
    if (isDashCVActive) return;
    try {
        const resp = await fetch('/api/edge/status');
        if (!resp.ok) return;
        const st = await resp.json();
        if (st && st.enabled && st.active) {
            if (st.stream_mode === 'webrtc' || st.webrtc_url) {
                const ok = await startEdgeWebRTC(st.node_id, st.webrtc_url);
                if (ok) return;
            }
            attachEdgeFeed(st.node_id, st.stream_url);
        }
    } catch (_) {}
}

document.addEventListener('DOMContentLoaded', checkEdgeFeedAndAttach);

// Initialize clock
function updateClock() {
    const now = new Date();
    const clockEl = document.getElementById('live-clock');
    if (clockEl) clockEl.textContent = now.toLocaleTimeString();
}
setInterval(updateClock, 1000);
updateClock();

// --- Integrated Camera & CV Controller ---
async function startDashboardCameraStream() {
    dashVideo = document.getElementById('dash-video');
    dashCanvas = document.getElementById('dash-canvas');
    const placeholder = document.getElementById('dash-cam-placeholder');
    const placeholderDesc = document.getElementById('placeholder-desc');
    const statusEl = document.getElementById('dash-cam-status');
    const dotEl = document.getElementById('dash-cam-dot');

    if (!dashVideo || !dashCanvas) return false;
    dashCtx = dashCanvas.getContext('2d');

    try {
        if (!dashStream) {
            dashStream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 1280 }, height: { ideal: 720 } },
                audio: false
            });
            dashVideo.srcObject = dashStream;
            syncVideoMirrorMode();

            await new Promise((resolve) => {
                dashVideo.onloadedmetadata = () => {
                    dashCanvas.width = dashVideo.videoWidth || 640;
                    dashCanvas.height = dashVideo.videoHeight || 480;
                    resolve();
                };
            });
        }

        if (statusEl) statusEl.textContent = 'Camera Active';
        if (dotEl) dotEl.style.background = '#10b981';
        if (placeholder) placeholder.classList.add('hidden');
        return true;
    } catch (err) {
        console.warn("Dashboard camera access:", err);
        if (statusEl) statusEl.textContent = 'Camera Unavailable';
        if (dotEl) dotEl.style.background = '#ef4444';

        let errHelp = "Could not access camera.";
        const errStr = String(err).toLowerCase();
        if (err.name === 'NotReadableError' || err.name === 'TrackStartError' || errStr.includes('device') || errStr.includes('in use')) {
            errHelp = "<strong>Camera is in use by another tab (Face Registration)</strong>.<br>On Windows, only one browser tab can access the webcam at a time. Close or stop camera in Face Registration to use it here.";
        } else if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
            errHelp = "Camera permission was denied in your browser. Please allow camera permissions in Chrome's address bar.";
        } else {
            errHelp = `Camera error: ${err.message || err}`;
        }

        if (placeholderDesc) {
            placeholderDesc.innerHTML = `<span style="color: #f87171;">${errHelp}</span>`;
        }
        if (placeholder) placeholder.classList.remove('hidden');
        return false;
    }
}

// Dashboard Tab Controller
function switchDashboardTab(tabName) {
    const paneFleet = document.getElementById('pane-fleet');
    const paneCamera = document.getElementById('pane-camera');
    const btnFleet = document.getElementById('btn-tab-fleet');
    const btnCamera = document.getElementById('btn-tab-camera');

    if (tabName === 'fleet') {
        if (paneFleet) paneFleet.style.display = 'flex';
        if (paneCamera) paneCamera.style.display = 'none';
        if (btnFleet) btnFleet.classList.add('active');
        if (btnCamera) btnCamera.classList.remove('active');
    } else {
        if (paneFleet) paneFleet.style.display = 'none';
        if (paneCamera) paneCamera.style.display = 'block';
        if (btnFleet) btnFleet.classList.remove('active');
        if (btnCamera) btnCamera.classList.add('active');
        fetchEnrolledFaces();
    }
}

function syncVideoMirrorMode() {
    if (!dashVideo) dashVideo = document.getElementById('dash-video');
    const modeSelect = document.getElementById('dash-cam-mode-select');
    const camMode = modeSelect ? modeSelect.value : 'cctv';
    if (dashVideo) {
        dashVideo.style.transform = (camMode === 'webcam') ? 'scaleX(-1)' : 'none';
    }
}

async function initDashboardCamera() {
    dashVideo = document.getElementById('dash-video');
    dashCanvas = document.getElementById('dash-canvas');
    if (!dashVideo || !dashCanvas) return;
    dashCtx = dashCanvas.getContext('2d');
    syncVideoMirrorMode();
    const modeSelect = document.getElementById('dash-cam-mode-select');
    if (modeSelect) {
        modeSelect.addEventListener('change', syncVideoMirrorMode);
    }
    // Keep camera in standby on load so it doesn't block background or throw errors
    const statusEl = document.getElementById('dash-cam-status');
    const dotEl = document.getElementById('dash-cam-dot');
    if (statusEl) statusEl.textContent = 'Camera Standby';
    if (dotEl) dotEl.style.background = '#94a3b8';
}

function drawDashIdleReticle() {
    if (isDashCVActive || !dashCtx) return;
    dashCtx.clearRect(0, 0, dashCanvas.width, dashCanvas.height);
    const w = dashCanvas.width;
    const h = dashCanvas.height;

    dashCtx.save();
    dashCtx.strokeStyle = 'rgba(59, 130, 246, 0.4)';
    dashCtx.lineWidth = 2;
    dashCtx.setLineDash([8, 8]);
    dashCtx.beginPath();
    dashCtx.ellipse(w / 2, h / 2, w * 0.22, h * 0.32, 0, 0, 2 * Math.PI);
    dashCtx.stroke();
    dashCtx.restore();

    requestAnimationFrame(drawDashIdleReticle);
}

function captureDashFrameBase64() {
    if (!dashVideo || dashVideo.readyState < 2) return null;
    const offscreen = document.createElement('canvas');
    offscreen.width = dashVideo.videoWidth || 640;
    offscreen.height = dashVideo.videoHeight || 480;
    const ctx = offscreen.getContext('2d');
    ctx.drawImage(dashVideo, 0, 0, offscreen.width, offscreen.height);
    return offscreen.toDataURL('image/jpeg', 0.85);
}

async function toggleDashCV() {
    const btn = document.getElementById('dash-btn-cv');
    const headerBtn = document.getElementById('header-btn-cv');
    const mqttBadge = document.getElementById('dash-mqtt-hud');
    const placeholder = document.getElementById('dash-cam-placeholder');

    if (!isDashCVActive) {
        // Boss Control: turn ON Raspberry Pi camera via /api/edge/control
        if (btn) { btn.textContent = 'Starting Pi Camera...'; btn.disabled = true; }
        if (headerBtn) { headerBtn.textContent = 'Starting...'; headerBtn.disabled = true; }

        try {
            await fetch('/api/edge/control', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ active: true })
            });

            // Wait up to ~6s for Pi camera to open and push its first preview frame
            let edgeStatus = null;
            for (let attempt = 0; attempt < 12; attempt++) {
                await new Promise(r => setTimeout(r, 500));
                const stResp = await fetch('/api/edge/status');
                if (stResp.ok) {
                    const st = await stResp.json();
                    if (st && st.enabled && st.active) {
                        edgeStatus = st;
                        break;
                    }
                }
            }

            if (btn) btn.disabled = false;
            if (headerBtn) headerBtn.disabled = false;

            // Try true WebRTC H.264 stream first; fall back to MJPEG if MediaMTX is not running on Pi
            const whepUrl = (edgeStatus && edgeStatus.webrtc_url) ? edgeStatus.webrtc_url : '/api/edge/whep';
            const nodeId = (edgeStatus && edgeStatus.node_id) ? edgeStatus.node_id : 'pi-node-01';
            const webrtcOk = await startEdgeWebRTC(nodeId, whepUrl);
            if (webrtcOk) {
                return;
            }
            if (edgeStatus) {
                attachEdgeFeed(edgeStatus.node_id, edgeStatus.stream_url);
                return;
            }
            // Even if first frame is still warming up, attach the Pi MJPEG feed
            attachEdgeFeed('pi-node-01', '/api/edge/video_feed');
            return;
        } catch (err) {
            console.error('Pi Edge start error:', err);
        }

        if (btn) {
            btn.disabled = false;
            btn.textContent = 'Start Live CV Monitor (Boss Control)';
            btn.classList.remove('active');
        }
        if (headerBtn) {
            headerBtn.disabled = false;
            headerBtn.textContent = 'Start';
        }
        return;
    } else {
        // Boss Control: turn OFF Raspberry Pi camera
        try {
            await fetch('/api/edge/control', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ active: false })
            });
        } catch (_) {}
        if (isEdgeStreamMode) {
            detachEdgeFeed();
        }
        isDashCVActive = false;
        if (btn) {
            btn.textContent = 'Start Live CV Monitor (Boss Control)';
            btn.classList.remove('active');
        }
        if (headerBtn) {
            headerBtn.textContent = 'Start';
        }
        if (mqttBadge) mqttBadge.style.display = 'none';
        if (dashCVInterval) clearInterval(dashCVInterval);
        if (dashCtx) dashCtx.clearRect(0, 0, dashCanvas.width, dashCanvas.height);
        if (placeholder) placeholder.classList.remove('hidden');
        drawDashIdleReticle();
    }
}

async function processDashLiveFrame() {
    if (isDashFrameInFlight) return;
    const frameBase64 = captureDashFrameBase64();
    if (!frameBase64) return;
    isDashFrameInFlight = true;

    const wsSelect = document.getElementById('dash-ws-select');
    const wsId = wsSelect ? wsSelect.value : 'WS-01';
    const modeSelect = document.getElementById('dash-cam-mode-select');
    const camMode = modeSelect ? modeSelect.value : 'auto';

    try {
        const resp = await fetch('/api/kiosk/process-frame', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                workstation_id: wsId,
                node_id: `dash-${wsId.toLowerCase()}`,
                image_base64: frameBase64,
                camera_mode: camMode
            })
        });

        if (resp.ok) {
            const data = await resp.json();
            updateDashHUD(data);
            drawDashBoxes(data);
        }
    } catch (err) {
        console.error("Dashboard live CV error:", err);
    } finally {
        isDashFrameInFlight = false;
    }
}

function updateDashHUD(data) {
    const nameEl = document.getElementById('dash-hud-name');
    const roleEl = document.getElementById('dash-hud-role');
    const stateEl = document.getElementById('dash-hud-state');
    const stateBox = document.getElementById('dash-hud-state-box');
    const modeBadge = document.getElementById('dash-cam-mode-badge');
    const laptopBadge = document.getElementById('dash-laptop-badge');

    const name = data.name || (data.num_faces > 0 ? 'Active Worker (Unregistered)' : 'Workstation Empty');
    const role = data.role || (data.num_faces > 0 ? 'Face Not Enrolled' : '--');
    const state = data.activity_state || (data.num_faces > 0 ? 'Screen-facing (Working)' : 'Workstation Empty');
    const conf = data.confidence ? `${(data.confidence * 100).toFixed(0)}%` : '';

    if (nameEl) nameEl.textContent = name;
    if (roleEl) roleEl.textContent = `Role: ${role}`;

    // Mode badge is hidden per UI design
    if (modeBadge) {
        modeBadge.style.display = 'none';
    }
    if (laptopBadge) {
        if (data.has_laptop) {
            laptopBadge.style.display = 'inline-flex';
            laptopBadge.textContent = 'Laptop Active';
        } else {
            laptopBadge.style.display = 'none';
        }
    }

    let borderColor = '#64748b';
    let colorClass = 'state-absent';

    if (state.includes('Screen-facing')) {
        borderColor = '#10b981';
        colorClass = 'state-working';
    } else if (state.includes('Doomscrolling') || state.includes('Phone') || state.includes('Audio')) {
        borderColor = '#ef4444';
        colorClass = 'state-chat';
    } else if (state.includes('Smiling') || state.includes('Distracted')) {
        borderColor = '#f59e0b';
        colorClass = 'state-away';
    } else if (state.includes('Dialogue') || state.includes('Conversing') || state.includes('Chit-Chat') || state.includes('Interaction')) {
        borderColor = '#ec4899';
        colorClass = 'state-chat';
    } else if (state.includes('Looking Away')) {
        borderColor = '#f59e0b';
        colorClass = 'state-away';
    }

    let talkIndicator = '';
    if (data.cctv_persons && data.cctv_persons.length > 0) {
        const totalPeople = Number.isFinite(data.total_people) ? data.total_people : data.cctv_persons.length;
        const interactions = (data.cctv_interactions && data.cctv_interactions.length) ? ` • ${data.cctv_interactions.length} Interaction` : '';
        talkIndicator = ` <span style="color: #06b6d4; font-size: 0.8rem; font-weight: 600;">• CCTV View (Total People: ${totalPeople}${interactions})</span>`;
    } else if (data.is_talking) {
        talkIndicator = ' <span style="color: #ec4899; font-size: 0.8rem; font-weight: 700;">• Lip Movement (Speaking)</span>';
    } else if (data.is_profile_view) {
        talkIndicator = ' <span style="color: #06b6d4; font-size: 0.8rem; font-weight: 600;">• Side/Profile View (Working)</span>';
    } else if (data.num_faces > 1 && state.includes('Screen-facing')) {
        talkIndicator = ' <span style="color: #10b981; font-size: 0.8rem; font-weight: 600;">• Silent / Focused</span>';
    }

    if (stateEl) stateEl.innerHTML = `<span style="font-weight: 700;">${state}</span>${talkIndicator}`;
    if (stateBox) stateBox.style.borderColor = borderColor;
}

function drawDashBoxes(data) {
    if (!dashCtx) return;
    dashCtx.clearRect(0, 0, dashCanvas.width, dashCanvas.height);

    const isMirrored = Boolean(dashVideo && dashVideo.style.transform === 'scaleX(-1)');
    const mapX = (x, w) => isMirrored ? Math.max(0, dashCanvas.width - (x + w)) : x;

    // 0. CCTV Multi-Person & Interaction Overlays
    if (data.cctv_persons && data.cctv_persons.length > 0) {
        const interactingNames = new Set();
        if (data.cctv_interactions && data.cctv_interactions.length > 0) {
            data.cctv_interactions.forEach(inter => {
                (inter.participants || []).forEach(p => interactingNames.add(p));
                const [ix, iy, iw, ih] = inter.bbox;
                const screenX = mapX(ix, iw);
                dashCtx.save();
                dashCtx.strokeStyle = '#dc2626';
                dashCtx.lineWidth = 3;
                dashCtx.strokeRect(screenX, iy, iw, ih);

                const label = `${inter.label} ${Number(inter.confidence || 0.91).toFixed(2)}`;
                dashCtx.font = 'bold 12px Inter, sans-serif';
                const tw = dashCtx.measureText(label).width;
                const pillX = screenX;
                const pillY = Math.max(0, iy - 24);
                dashCtx.fillStyle = '#dc2626';
                dashCtx.fillRect(pillX, pillY, tw + 14, 24);
                dashCtx.fillStyle = '#ffffff';
                dashCtx.fillText(label, pillX + 7, pillY + 16);
                dashCtx.restore();
            });
        }

        data.cctv_persons.forEach(p => {
            if ((p.activity_state === 'Dialogue / Conversing' || p.activity_state === 'Chit-Chat / Interaction') && interactingNames.has(p.name)) {
                return; // Covered by unified Interaction cluster box
            }
            const [px, py, pw, ph] = p.bbox;
            const screenX = mapX(px, pw);
            dashCtx.save();

            let strokeColor = '#16a34a';
            if (p.has_phone || p.activity_state.includes('Phone')) {
                strokeColor = '#dc2626';
            } else if (p.activity_state.includes('Speaking') || p.activity_state.includes('Dialogue') || p.activity_state.includes('Conversing') || p.activity_state.includes('Chit-Chat')) {
                strokeColor = '#be185d';
            } else if (p.activity_state.includes('Away') || p.activity_state.includes('Idle') || p.activity_state.includes('Slouching')) {
                strokeColor = '#d97706';
            }

            dashCtx.strokeStyle = strokeColor;
            dashCtx.lineWidth = 3;
            dashCtx.strokeRect(screenX, py, pw, ph);

            const label = `${p.name} (${p.activity_state}) ${Number(p.confidence || 0.95).toFixed(2)}`;
            dashCtx.font = 'bold 12px Inter, sans-serif';
            const tw = dashCtx.measureText(label).width;
            const pillY = Math.max(0, py - 24);
            dashCtx.fillStyle = strokeColor;
            dashCtx.fillRect(screenX, pillY, tw + 14, 24);
            dashCtx.fillStyle = '#ffffff';
            dashCtx.fillText(label, screenX + 7, pillY + 16);
            dashCtx.restore();
        });
    } else if (data.faces_bbox && data.faces_bbox.length > 0) {
        // 1. Draw Face Boxes (Webcam mode)
        data.faces_bbox.forEach((box, idx) => {
            const [x, y, w, h] = box;
            const screenX = mapX(x, w);
            dashCtx.save();

            let strokeColor = '#10b981';
            const person = (data.identified_faces && data.identified_faces[idx]) ? data.identified_faces[idx] : null;
            const personName = person ? person.name : (idx === 0 ? (data.name || 'Worker') : 'Colleague');
            let label = personName;

            if (idx === 0) {
                // Primary face (Workstation worker)
                const isPhoneDistracted = (data.activity_state && (data.activity_state.includes('Phone') || data.activity_state.includes('Doomscrolling') || data.activity_state.includes('Audio'))) || data.has_phone;
                const isSpeaking = data.primary_talking || (data.activity_state && (data.activity_state.includes('Dialogue') || data.activity_state.includes('Conversing') || data.activity_state.includes('Chit-Chat')));
                const isLookingAway = data.activity_state && data.activity_state.includes('Looking Away');
                const isAbsent = data.activity_state && data.activity_state.includes('Absence');

                if (isPhoneDistracted) {
                    if (data.activity_state && (data.activity_state.includes('Audio') || data.activity_state.includes('Call'))) {
                        label = `${personName} (Phone Audio / Call)`;
                    } else {
                        label = `${personName} (Phone Distracted)`;
                    }
                    strokeColor = '#ef4444'; // Red
                } else if (isSpeaking) {
                    label = `${personName} (Speaking)`;
                    strokeColor = '#ec4899'; // Pink / Interaction
                } else if (isLookingAway) {
                    label = `${personName} (Looking Away)`;
                    strokeColor = '#f59e0b'; // Amber / Yellow
                } else if (isAbsent) {
                    label = `${personName} (Away)`;
                    strokeColor = '#64748b'; // Slate
                } else {
                    label = `${personName} (Focused)`;
                    strokeColor = '#10b981'; // Green
                }
            } else {
                // Secondary / Colleague face
                if (data.colleague_talking) {
                    label = `${personName} (Speaking)`;
                    strokeColor = '#ec4899';
                } else {
                    label = `${personName} (Quiet / Background)`;
                    strokeColor = '#94a3b8';
                }
            }

            dashCtx.strokeStyle = strokeColor;
            dashCtx.lineWidth = 3;
            dashCtx.strokeRect(screenX, y, w, h);

            dashCtx.fillStyle = strokeColor;
            dashCtx.font = '12px Inter, sans-serif';
            const textWidth = dashCtx.measureText(label).width;
            dashCtx.fillRect(screenX, Math.max(0, y - 20), textWidth + 10, 20);

            dashCtx.fillStyle = '#000000';
            dashCtx.fillText(label, screenX + 5, Math.max(14, y - 5));
            dashCtx.restore();
        });
    } else if (data.person_boxes && data.person_boxes.length > 0) {
        // Draw person bounding box for profile / side view / back of head
        data.person_boxes.forEach((box, idx) => {
            const [x, y, w, h] = box;
            const screenX = mapX(x, w);
            dashCtx.save();

            const personName = data.name || 'Worker';
            const label = `${personName} (Side/Profile View - Working)`;
            const strokeColor = '#10b981';

            dashCtx.strokeStyle = strokeColor;
            dashCtx.lineWidth = 2.5;
            dashCtx.setLineDash([6, 4]);
            dashCtx.strokeRect(screenX, y, w, h);

            dashCtx.fillStyle = strokeColor;
            dashCtx.font = 'bold 12px Inter, sans-serif';
            const textWidth = dashCtx.measureText(label).width;
            dashCtx.fillRect(screenX, Math.max(0, y - 22), textWidth + 10, 22);

            dashCtx.fillStyle = '#ffffff';
            dashCtx.fillText(label, screenX + 5, Math.max(15, y - 6));
            dashCtx.restore();
        });
    }

    // 2. Draw Detected Objects (e.g. Phone, Laptop, Monitor, Keyboard)
    if (data.objects && data.objects.length > 0) {
        data.objects.forEach(obj => {
            // When CCTV persons or faces are already tracked, skip redundant full-body person box
            if (obj.label === 'person' && ((data.cctv_persons && data.cctv_persons.length > 0) || (data.faces_bbox && data.faces_bbox.length > 0))) {
                return;
            }
            const [ox, oy, ow, oh] = obj.box;
            const screenX = mapX(ox, ow);
            dashCtx.save();

            let color = '#3b82f6';
            let objName = obj.label;
            if (obj.label === 'cell phone') {
                color = '#ef4444';
                objName = 'Cell Phone';
            } else if (obj.label === 'laptop') {
                color = '#06b6d4';
                objName = 'Laptop';
            } else if (obj.label === 'monitor' || obj.label === 'tv') {
                color = '#3b82f6';
                objName = 'Monitor';
            } else if (obj.label === 'keyboard') {
                color = '#8b5cf6';
                objName = 'Keyboard';
            }

            dashCtx.strokeStyle = color;
            dashCtx.lineWidth = 2.5;
            dashCtx.setLineDash([6, 4]);
            dashCtx.strokeRect(screenX, oy, ow, oh);

            dashCtx.fillStyle = color;
            dashCtx.font = 'bold 12px Inter, sans-serif';
            const labelText = `${objName} (${(obj.confidence * 100).toFixed(0)}%)`;
            const tw = dashCtx.measureText(labelText).width;
            dashCtx.fillRect(screenX, Math.max(0, oy - 22), tw + 10, 22);

            dashCtx.fillStyle = '#ffffff';
            dashCtx.fillText(labelText, screenX + 5, Math.max(15, oy - 6));
            dashCtx.restore();
        });
    }
}

// Fetch and render enrolled faces in dashboard
async function fetchEnrolledFaces() {
    const listEl = document.getElementById('dash-enrolled-list');
    const countEl = document.getElementById('dash-enrolled-count');
    if (!listEl) return;
    listEl.innerHTML = '<div style="padding: 12px; color: #94a3b8; font-size: 0.8rem;">Loading enrolled faces...</div>';

    try {
        const res = await fetch('/api/kiosk/enrolled');
        if (res.ok) {
            const data = await res.json();
            const enrolled = data.enrolled || [];
            if (countEl) countEl.textContent = enrolled.length;

            if (enrolled.length === 0) {
                listEl.innerHTML = '<div style="padding: 14px; color: #64748b; font-size: 0.82rem; font-style: italic;">No faces registered in SQLite yet. Click "+ Enroll Face" above to enroll!</div>';
                return;
            }

            listEl.innerHTML = enrolled.map(e => `
                <div class="enrolled-row" id="enrolled-row-${e.emp_id}">
                    <div>
                        <div style="font-weight: 700; font-size: 0.88rem; color: #0f172a;">${escapeHtml(e.name)}</div>
                        <div style="font-size: 0.76rem; color: #64748b;">${escapeHtml(e.role)} • <code style="background: #e2e8f0; padding: 2px 6px; border-radius: 4px; color: #1e293b;">${e.workstation}</code> (${e.emp_id})</div>
                    </div>
                    <div style="display: flex; align-items: center; gap: 8px;">
                        <span style="font-size: 0.72rem; background: #ecfdf5; border: 1px solid #a7f3d0; color: #059669; padding: 4px 8px; border-radius: 12px; font-weight: 700;">
                            Enrolled
                        </span>
                        <button class="btn-delete-emp" onclick="deleteEmployeePrompt('${e.emp_id}', '${escapeHtml(e.name)}')" title="Delete employee & wipe biometric face embeddings">
                            Delete
                        </button>
                    </div>
                </div>
            `).join('');
        }
    } catch (err) {
        listEl.innerHTML = `<div style="padding: 12px; color: #ef4444; font-size: 0.8rem;">Error: ${err}</div>`;
    }
}

// Prompt & delete employee profile
async function deleteEmployeePrompt(empId, empName) {
    const confirmed = window.confirm(
        `Are you sure you want to delete employee "${empName}" (${empId})?\n\n` +
        `This will:\n` +
        `1. Delete the employee record from the SQLite database\n` +
        `2. Completely wipe their facial biometric embeddings from the AI Face Engine\n` +
        `3. Clear duplicate detection blocks so this face can be re-enrolled\n\n` +
        `Proceed with deletion?`
    );
    if (!confirmed) return;

    const row = document.getElementById(`enrolled-row-${empId}`);
    if (row) {
        row.style.opacity = '0.5';
        row.style.pointerEvents = 'none';
    }

    try {
        const resp = await fetch(`/api/employees/${encodeURIComponent(empId)}`, {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' }
        });
        const data = await resp.json();
        if (resp.ok && data.success) {
            showToastNotification(`Deleted "${empName}" (${empId}). Face embeddings removed from AI memory.`);
            await fetchEnrolledFaces();
            if (typeof fetchStatsSummary === 'function') {
                fetchStatsSummary();
            }
        } else {
            showToastNotification(`Failed to delete: ${data.error || 'Server error'}`, true);
            if (row) {
                row.style.opacity = '1';
                row.style.pointerEvents = 'auto';
            }
        }
    } catch (err) {
        showToastNotification(`Network error while deleting employee: ${err}`, true);
        if (row) {
            row.style.opacity = '1';
            row.style.pointerEvents = 'auto';
        }
    }
}

// Toast notification helper
function showToastNotification(msg, isError = false) {
    const toast = document.getElementById('dash-toast');
    if (!toast) {
        alert(msg);
        return;
    }
    toast.textContent = msg;
    toast.style.borderLeftColor = isError ? '#ef4444' : '#10b981';
    toast.style.display = 'block';
    setTimeout(() => {
        toast.style.display = 'none';
    }, 4500);
}

// Helper to sanitize HTML strings
function escapeHtml(str) {
    if (!str) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

// --- Donut Chart ---
function initDonutChart(percentages, totalHours) {
    const canvas = document.getElementById('activityDonutChart');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    percentages = percentages || {};

    const valWorking = percentages["Screen-facing (Working)"] || 0;
    const valAway = percentages["Looking Away (Not Engaged)"] || 0;
    const valChat = percentages["Possible Interaction (Dialogue)"] ?? percentages["Possible Interaction (Chit-Chat)"] ?? 0;
    const valPhone = percentages["Phone Usage (Distraction)"] || 0;
    const valAbsent = percentages["Workstation Absence (Away)"] || 0;
    const sum = valWorking + valAway + valChat + valPhone + valAbsent;

    const dataValues = sum > 0 ? [valWorking, valAway, valChat, valPhone, valAbsent] : [1];
    const bgColors = sum > 0 ? ['#10b981', '#f59e0b', '#ec4899', '#ef4444', '#64748b'] : ['#334155'];
    const labels = sum > 0 ? ['Screen-facing', 'Looking Away', 'Dialogue / Conversing', 'Phone Usage', 'Absence'] : ['No Activity Data'];

    donutChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: dataValues,
                backgroundColor: bgColors,
                borderWidth: 0,
                hoverOffset: sum > 0 ? 4 : 0
            }]
        },
        options: {
            cutout: '72%',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            if (sum === 0) return 'No activity logged yet';
                            return `${context.label}: ${context.raw.toFixed(1)}%`;
                        }
                    }
                }
            }
        }
    });

    const totalEl = document.getElementById('donut-total-hrs');
    if (totalEl) totalEl.textContent = totalHours || '0.0h';
    renderCustomLegend(percentages);
}

function updateDonutChart(percentages, totalHours) {
    if (!donutChart) {
        initDonutChart(percentages, totalHours);
        return;
    }
    percentages = percentages || {};
    const valWorking = percentages["Screen-facing (Working)"] || 0;
    const valAway = percentages["Looking Away (Not Engaged)"] || 0;
    const valChat = percentages["Possible Interaction (Dialogue)"] ?? percentages["Possible Interaction (Chit-Chat)"] ?? 0;
    const valPhone = percentages["Phone Usage (Distraction)"] || 0;
    const valAbsent = percentages["Workstation Absence (Away)"] || 0;
    const sum = valWorking + valAway + valChat + valPhone + valAbsent;

    if (sum > 0) {
        donutChart.data.labels = ['Screen-facing', 'Looking Away', 'Dialogue / Conversing', 'Phone Usage', 'Absence'];
        donutChart.data.datasets[0].data = [valWorking, valAway, valChat, valPhone, valAbsent];
        donutChart.data.datasets[0].backgroundColor = ['#10b981', '#f59e0b', '#ec4899', '#ef4444', '#64748b'];
        donutChart.data.datasets[0].hoverOffset = 4;
    } else {
        donutChart.data.labels = ['No Activity Data'];
        donutChart.data.datasets[0].data = [1];
        donutChart.data.datasets[0].backgroundColor = ['#334155'];
        donutChart.data.datasets[0].hoverOffset = 0;
    }
    donutChart.update();

    const totalEl = document.getElementById('donut-total-hrs');
    if (totalEl) totalEl.textContent = totalHours || '0.0h';
    renderCustomLegend(percentages);
}

function renderCustomLegend(percentages) {
    percentages = percentages || {};
    const legendEl = document.getElementById('donut-custom-legend');
    if (!legendEl) return;
    const chatPct = percentages["Possible Interaction (Dialogue)"] ?? percentages["Possible Interaction (Chit-Chat)"] ?? 0;
    const items = [
        { label: 'Screen-facing', pct: (percentages["Screen-facing (Working)"] || 0).toFixed(1), color: '#10b981' },
        { label: 'Looking Away', pct: (percentages["Looking Away (Not Engaged)"] || 0).toFixed(1), color: '#f59e0b' },
        { label: 'Dialogue / Conversing', pct: chatPct.toFixed(1), color: '#ec4899' },
        { label: 'Phone Usage', pct: (percentages["Phone Usage (Distraction)"] || 0).toFixed(1), color: '#ef4444' },
        { label: 'Absence', pct: (percentages["Workstation Absence (Away)"] || 0).toFixed(1), color: '#64748b' }
    ];

    legendEl.innerHTML = items.map(item => `
        <div class="legend-item">
            <div class="legend-left">
                <span class="legend-color" style="background: ${item.color};"></span>
                <span>${item.label}</span>
            </div>
            <span style="font-weight: 600;">${item.pct}%</span>
        </div>
    `).join('');
}

// Render Metric Cards
function updateMetricCards(data) {
    if (data.activity_totals_hours) {
        const setVal = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val; };
        setVal('val-screen-time', data.activity_totals_hours["Screen-facing (Working)"] || '0.0h');
        setVal('val-away-time', data.activity_totals_hours["Looking Away (Not Engaged)"] || '0.0h');
        setVal('val-chat-time', data.activity_totals_hours["Possible Interaction (Dialogue)"] || data.activity_totals_hours["Possible Interaction (Chit-Chat)"] || '0.0h');
        setVal('val-absent-time', data.activity_totals_hours["Workstation Absence (Away)"] || '0.0h');
    }
    if (data.percentages) {
        const setPct = (id, key, fallbackKey) => {
            const el = document.getElementById(id);
            const val = data.percentages[key] ?? (fallbackKey ? data.percentages[fallbackKey] : 0) ?? 0;
            if (el) el.textContent = `${val.toFixed(1)}% of day`;
        };
        setPct('pct-screen-time', "Screen-facing (Working)");
        setPct('pct-away-time', "Looking Away (Not Engaged)");
        setPct('pct-chat-time', "Possible Interaction (Dialogue)", "Possible Interaction (Chit-Chat)");
        setPct('pct-absent-time', "Workstation Absence (Away)");
    }
    if (data.mqtt_status) {
        const vpsEl = document.getElementById('vps-status-text');
        if (vpsEl) {
            vpsEl.textContent = data.mqtt_status.connected ? `MQTT: Connected (${data.mqtt_status.topic})` : 'MQTT: Reconnecting...';
        }
    }
}

// Render Workstation Cards
function renderWorkstations(workstations) {
    const container = document.getElementById('workstations-container');
    if (!container) return;
    container.innerHTML = '';

    const countEl = document.getElementById('monitored-stations-count');
    if (countEl) {
        countEl.textContent = `${workstations.length} Registered Station${workstations.length === 1 ? '' : 's'}`;
    }

    workstations.forEach(ws => {
        let badgeClass = 'badge-absent';
        let statusBadgeText = 'Standby';
        let statusColor = '#64748b';
        let fillColor = '#64748b';

        const isOnline = ws.status === 'online' && ws.last_update && (Date.now() / 1000 - ws.last_update < 12);

        let previewMarkup = '';

        if (!isOnline) {
            badgeClass = 'badge-absent';
            statusBadgeText = 'Standby';
            previewMarkup = `
                <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100%; color: #94a3b8; font-size: 0.8rem; text-align: center; gap: 4px;">
                    <span style="font-weight: 600; color: #64748b; font-size: 0.88rem;">Standby / Idle Desk</span>
                    <span style="font-size: 0.72rem; color: #94a3b8;">Awaiting telemetry stream via MQTT</span>
                </div>
            `;
        } else {
            const confPct = Math.round((ws.confidence || 0.95) * 100);
            const state = ws.activity_state || 'Screen-facing (Working)';

            if (state.includes('Screen-facing')) {
                badgeClass = 'badge-screen';
                statusBadgeText = 'Screen-facing';
                statusColor = '#059669';
                fillColor = '#10b981';
            } else if (state.includes('Dialogue') || state.includes('Conversing') || state.includes('Chit-Chat') || state.includes('Interaction')) {
                badgeClass = 'badge-chat';
                statusBadgeText = 'Conversing';
                statusColor = '#db2777';
                fillColor = '#ec4899';
            } else if (state.includes('Looking Away')) {
                badgeClass = 'badge-away';
                statusBadgeText = 'Looking Away';
                statusColor = '#d97706';
                fillColor = '#f59e0b';
            } else if (state.includes('Doomscrolling') || state.includes('Phone')) {
                badgeClass = 'badge-chat';
                statusBadgeText = 'Doomscrolling';
                statusColor = '#dc2626';
                fillColor = '#ef4444';
            } else {
                badgeClass = 'badge-absent';
                statusBadgeText = 'Absence';
                statusColor = '#64748b';
                fillColor = '#94a3b8';
            }

            const initial = (ws.emp_name && ws.emp_name !== 'Unknown') ? ws.emp_name.charAt(0).toUpperCase() : 'W';

            previewMarkup = `
                <div class="ws-active-telemetry">
                    <div class="ws-avatar-circle" style="background: ${fillColor};">
                        ${initial}
                    </div>
                    <div class="ws-telemetry-info">
                        <div class="ws-status-line">
                            <span class="ws-pulse-live" style="background: ${fillColor};"></span>
                            <span style="color: ${statusColor}; font-weight: 700;">${state}</span>
                        </div>
                        <div class="ws-conf-meter">
                            <span>Confidence: ${confPct}%</span>
                            <div class="ws-meter-bar">
                                <div class="ws-meter-fill" style="width: ${confPct}%; background: ${fillColor};"></div>
                            </div>
                        </div>
                        <div style="font-size: 0.72rem; color: #64748b; margin-top: 2px;">
                            Live stream on <code>smartwork/telemetry</code>
                        </div>
                    </div>
                </div>
            `;
        }

        let flagBarMarkup = '';
        if (ws.prolonged_dialogue || ws.dialogue_flag) {
            const isChit = ws.dialogue_flag === 'chit_chat';
            const isWork = ws.dialogue_flag === 'not_chit_chat';
            const statusText = isChit ? 'Flagged: Chit-Chat' : (isWork ? 'Work-Related Dialogue' : `Prolonged Dialogue (${Math.round(ws.chat_sec || 0)}s)`);
            flagBarMarkup = `
                <div style="display:flex; align-items:center; justify-content:space-between; gap:6px; padding:6px 10px; background:#fdf2f8; border:1px solid #fbcfe8; border-radius:8px; margin-top:8px; font-size:0.75rem;">
                    <span style="font-weight:700; color:#be185d;">${statusText}</span>
                    <div style="display:flex; gap:4px;">
                        <button type="button" onclick="flagDialogue('${ws.emp_id}', true)" style="padding:2px 7px; border-radius:6px; border:1px solid #fecdd3; background:${isChit ? '#dc2626' : '#fff'}; color:${isChit ? '#fff' : '#dc2626'}; font-weight:700; cursor:pointer; font-size:0.72rem;">Chit-Chat</button>
                        <button type="button" onclick="flagDialogue('${ws.emp_id}', false)" style="padding:2px 7px; border-radius:6px; border:1px solid #bbf7d0; background:${isWork ? '#059669' : '#fff'}; color:${isWork ? '#fff' : '#059669'}; font-weight:700; cursor:pointer; font-size:0.72rem;">Not Chit-Chat</button>
                    </div>
                </div>
            `;
        }

        const card = document.createElement('div');
        card.className = `ws-node-card ${isOnline ? 'online' : ''}`;
        card.innerHTML = `
            <div class="ws-header">
                <div>
                    <span class="ws-id">${ws.workstation_id}</span>
                    <span style="font-size: 0.88rem; font-weight: 700; color: #0f172a; margin-left: 6px;">${ws.emp_name}</span>
                    <span style="font-size: 0.76rem; color: #2563eb; font-weight: 600; margin-left: 4px;">• ${ws.emp_role || 'Team Member'}</span>
                </div>
                <span class="ws-status-badge ${badgeClass}">${statusBadgeText}</span>
            </div>

            <div class="ws-canvas-preview">
                ${previewMarkup}
            </div>
            ${flagBarMarkup}

            <div class="ws-details">
                <span>Node: ${ws.node_id}</span>
                <span>Active Model: YuNet+SFace+YOLO</span>
            </div>
        `;
        container.appendChild(card);
    });
}

// Render Leaderboard
function renderLeaderboard(data) {
    currentLeaderboardData = data;
    const tbody = document.getElementById('leaderboardBody');
    if (!tbody) return;
    tbody.innerHTML = '';

    data.forEach(emp => {
        let barColor = '#10b981';
        if (emp.productivity_score < 50) barColor = '#ef4444';
        else if (emp.productivity_score < 75) barColor = '#f59e0b';

        const isChit = emp.dialogue_flag === 'chit_chat';
        const isWork = emp.dialogue_flag === 'not_chit_chat';
        const hasLongDialogue = Boolean(emp.prolonged_dialogue);
        const chatSec = Math.round(emp.chat_sec || 0);

        let reviewCellHtml = `<span style="color:#94a3b8; font-size:0.78rem;">—</span>`;
        if (hasLongDialogue || emp.dialogue_flag || chatSec > 0) {
            const labelHint = hasLongDialogue
                ? `<div style="font-size:0.72rem; font-weight:700; color:#be185d; margin-bottom:4px;">Prolonged (${chatSec}s)</div>`
                : `<div style="font-size:0.72rem; color:#64748b; margin-bottom:4px;">${chatSec}s conversing</div>`;
            const clearBtn = emp.dialogue_flag
                ? `<button type="button" onclick="flagDialogue('${emp.emp_id}', null)" style="padding:3px 7px; border-radius:6px; border:1px solid #cbd5e1; background:#f8fafc; color:#475569; font-weight:600; cursor:pointer; font-size:0.72rem;">Reset</button>`
                : '';
            reviewCellHtml = `
                <div>
                    ${labelHint}
                    <div style="display:flex; gap:5px; flex-wrap:wrap;">
                        <button type="button" onclick="flagDialogue('${emp.emp_id}', true)" style="padding:3px 8px; border-radius:6px; border:1px solid #fecdd3; background:${isChit ? '#dc2626' : '#fff'}; color:${isChit ? '#fff' : '#dc2626'}; font-weight:700; cursor:pointer; font-size:0.72rem;">Chit-Chat</button>
                        <button type="button" onclick="flagDialogue('${emp.emp_id}', false)" style="padding:3px 8px; border-radius:6px; border:1px solid #bbf7d0; background:${isWork ? '#059669' : '#fff'}; color:${isWork ? '#fff' : '#059669'}; font-weight:700; cursor:pointer; font-size:0.72rem;">Not Chit-Chat</button>
                        ${clearBtn}
                    </div>
                </div>
            `;
        }

        const row = document.createElement('tr');
        row.innerHTML = `
            <td>
                <div class="emp-cell">
                    <div class="emp-avatar">${emp.name.charAt(0)}</div>
                    <div>
                        <div style="font-weight: 600;">${emp.name}</div>
                        <div class="emp-id-sub">${emp.emp_id}</div>
                    </div>
                </div>
            </td>
            <td><span style="color: #2563eb; font-weight: 600; font-size: 0.85rem;">${emp.role || 'Team Member'}</span></td>
            <td><strong style="color: #0f172a;">${emp.workstation}</strong></td>
            <td><span style="color: #475569;">${emp.department}</span></td>
            <td style="color: #059669; font-weight: 700;">${emp.work_hours}</td>
            <td style="color: #d97706; font-weight: 600;">${emp.idle_hours}</td>
            <td style="color: #db2777; font-weight: 700;">${emp.chat_hours}</td>
            <td style="color: #64748b; font-weight: 600;">${emp.absent_hours}</td>
            <td>
                <div class="score-bar-wrapper">
                    <span style="font-weight: 700; width: 45px;">${emp.productivity_score}%</span>
                    <div class="progress-bar-bg">
                        <div class="progress-bar-fill" style="width: ${emp.productivity_score}%; background: ${barColor};"></div>
                    </div>
                </div>
            </td>
            <td>
                <span class="badge-tag ${emp.status_color}">${emp.status_tag}</span>
            </td>
            <td>
                ${reviewCellHtml}
            </td>
        `;
        tbody.appendChild(row);
    });
}

function filterLeaderboard() {
    const q = document.getElementById('employeeSearch').value.toLowerCase();
    const filtered = currentLeaderboardData.filter(e => 
        e.name.toLowerCase().includes(q) ||
        (e.role && e.role.toLowerCase().includes(q)) ||
        e.emp_id.toLowerCase().includes(q) ||
        e.department.toLowerCase().includes(q) ||
        e.workstation.toLowerCase().includes(q)
    );
    renderLeaderboard(filtered);
}

// Render Real-time Activity Feed
function renderFeed(feedItems) {
    const feedContainer = document.getElementById('activityFeed');
    if (!feedContainer) return;
    feedContainer.innerHTML = '';

    if (!feedItems || feedItems.length === 0) {
        feedContainer.innerHTML = `
            <div style="color: #64748b; font-size: 0.85rem; font-style: italic; padding: 16px 20px;">
                No telemetry packets logged yet. Start edge camera or simulation to receive live packets.
            </div>
        `;
        return;
    }

    feedItems.slice(0, 8).forEach(item => {
        const div = document.createElement('div');
        div.className = 'feed-item';
        div.innerHTML = `
            <div>
                <strong>${item.emp_name || item.emp_id}</strong> on <code>${item.device_id}</code>:
                <span>${item.activity_type}</span>
            </div>
            <div style="color: #94a3b8; font-size: 0.75rem;">
                Conf: ${(item.confidence * 100).toFixed(0)}% | ${item.duration_sec}s
            </div>
        `;
        feedContainer.appendChild(div);
    });
}

// Render Supervisor Prolonged Dialogue Review Panel
function renderDialogueReview(alerts) {
    const section = document.getElementById('dialogue-review-section');
    const list = document.getElementById('dialogue-review-list');
    if (!section || !list) return;

    if (!alerts || alerts.length === 0) {
        section.style.display = 'none';
        list.innerHTML = '';
        return;
    }

    section.style.display = 'block';
    list.innerHTML = alerts.map(a => {
        const isChit = a.dialogue_flag === 'chit_chat';
        const isWork = a.dialogue_flag === 'not_chit_chat';
        const statusPill = isChit
            ? '<span style="background:#fef2f2; color:#dc2626; border:1px solid #fecaca; padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:700;">Flagged: Chit-Chat</span>'
            : (isWork
                ? '<span style="background:#ecfdf5; color:#059669; border:1px solid #a7f3d0; padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:700;">Work-Related (Not Chit-Chat)</span>'
                : '<span style="background:#fdf2f8; color:#be185d; border:1px solid #fbcfe8; padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:700;">Pending Review</span>');
        const clearBtn = a.dialogue_flag
            ? `<button type="button" onclick="flagDialogue('${a.emp_id}', null)" class="btn-sm" style="background:#f8fafc; border:1px solid #cbd5e1; color:#475569; font-weight:600;">Reset</button>`
            : '';

        return `
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; padding:10px 14px; background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px;">
                <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                    <strong style="color:#0f172a;">${a.name}</strong>
                    <span style="color:#64748b; font-size:0.82rem;">(${a.workstation})</span>
                    <span style="color:#db2777; font-weight:700; font-size:0.84rem;">${Math.round(a.chat_sec || 0)}s conversing</span>
                    ${statusPill}
                </div>
                <div style="display:flex; gap:8px; align-items:center;">
                    <button type="button" onclick="flagDialogue('${a.emp_id}', true)" class="btn-sm" style="background:${isChit ? '#dc2626' : '#fff'}; border:1.5px solid #fecaca; color:${isChit ? '#fff' : '#dc2626'}; font-weight:700;">Flag as Chit-Chat</button>
                    <button type="button" onclick="flagDialogue('${a.emp_id}', false)" class="btn-sm" style="background:${isWork ? '#059669' : '#fff'}; border:1.5px solid #a7f3d0; color:${isWork ? '#fff' : '#059669'}; font-weight:700;">Not Chit-Chat (Work)</button>
                    ${clearBtn}
                </div>
            </div>
        `;
    }).join('');
}

window.flagDialogue = async function(empId, isChitChat) {
    try {
        const res = await fetch('/api/dialogue/flag', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ emp_id: empId, is_chit_chat: isChitChat })
        });
        const data = await res.json();
        if (res.ok && data.success) {
            const msg = isChitChat === true
                ? `Flagged ${empId} as Chit-Chat`
                : (isChitChat === false ? `Marked ${empId} as Work-Related Dialogue` : `Cleared dialogue flag for ${empId}`);
            if (typeof showDashToast === 'function') showDashToast(msg, 'success');
            if (data.summary) {
                updateMetricCards(data.summary);
                updateDonutChart(data.summary.percentages, data.summary.total_monitored_hours);
                if (data.summary.live_workstations) renderWorkstations(data.summary.live_workstations);
                if (data.summary.leaderboard) renderLeaderboard(data.summary.leaderboard);
                renderDialogueReview(data.summary.prolonged_dialogue_alerts || []);
            } else {
                fetchDashboardData();
            }
        }
    } catch (err) {
        console.error('Dialogue flag error:', err);
    }
};

// Fetch Full Dashboard Data
async function fetchDashboardData() {
    try {
        const res = await fetch('/api/stats/summary');
        if (res.ok) {
            const data = await res.json();
            updateMetricCards(data);
            updateDonutChart(data.percentages, data.total_monitored_hours);
            if (data.live_workstations) renderWorkstations(data.live_workstations);
            if (data.leaderboard) renderLeaderboard(data.leaderboard);
            if (data.recent_feed) renderFeed(data.recent_feed);
            renderDialogueReview(data.prolonged_dialogue_alerts || []);
            if (typeof data.session_paused === 'boolean') {
                updateSessionPauseUI(data.session_paused);
            }
        }
    } catch (err) {
        console.error("Dashboard fetch error:", err);
    }
}

// WebSocket Live Updates
function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws`;
    const socket = new WebSocket(wsUrl);

    socket.onopen = () => {
        const statusEl = document.getElementById('vps-status-text');
        if (statusEl) statusEl.textContent = 'MQTT Broker: Live Sync';
    };

    socket.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === 'telemetry_update') {
            const ws = msg.workstation;
            const feedContainer = document.getElementById('activityFeed');
            if (feedContainer) {
                const div = document.createElement('div');
                div.className = 'feed-item';
                const laptopTag = ws.has_laptop ? ' <span style="background: rgba(6,182,212,0.15); color: #06b6d4; padding: 1px 6px; border-radius: 4px; font-size: 0.72rem; font-weight: 600;">Laptop</span>' : '';
                const modeTag = ws.camera_mode && ws.camera_mode !== 'auto' ? ` <span style="color: #94a3b8; font-size: 0.72rem;">[${ws.camera_mode.toUpperCase()}]</span>` : '';
                div.innerHTML = `
                    <div>
                        <strong>${ws.emp_name || ws.emp_id}</strong> on <code>${ws.workstation_id}</code>${modeTag}${laptopTag}:
                        <span>${ws.activity_state}</span>
                    </div>
                    <div style="color: #34d399; font-size: 0.75rem;">
                        Live Conf: ${(ws.confidence * 100).toFixed(0)}% | MQTT
                    </div>
                `;
                feedContainer.insertBefore(div, feedContainer.firstChild);
                if (feedContainer.children.length > 8) feedContainer.removeChild(feedContainer.lastChild);
            }
            if (isEdgeStreamMode && ws && ws.activity_state) {
                setDashHudState(ws.activity_state, getActivityColor(ws.activity_state));
                if ((ws.activity_state.includes('Absence') || ws.activity_state.includes('Away')) && dashCtx && dashCanvas) {
                    dashCtx.clearRect(0, 0, dashCanvas.width, dashCanvas.height);
                }
            }
            fetchDashboardData();
            if (msg.alert_triggered && typeof showDashToast === 'function') {
                showDashToast(`Email Alert Sent: ${msg.alert_triggered}`, 'warning');
            }
        } else if (msg.type === 'dialogue_flag_update') {
            if (msg.summary) {
                updateMetricCards(msg.summary);
                updateDonutChart(msg.summary.percentages, msg.summary.total_monitored_hours);
                if (msg.summary.live_workstations) renderWorkstations(msg.summary.live_workstations);
                if (msg.summary.leaderboard) renderLeaderboard(msg.summary.leaderboard);
                renderDialogueReview(msg.summary.prolonged_dialogue_alerts || []);
            } else {
                fetchDashboardData();
            }
        } else if (msg.type === 'session_pause_update') {
            updateSessionPauseUI(Boolean(msg.paused));
        } else if (msg.type === 'edge_overlay') {
            drawEdgeOverlay(msg.overlay);
        } else if (msg.type === 'edge_overlay_clear') {
            if (dashCtx && dashCanvas) dashCtx.clearRect(0, 0, dashCanvas.width, dashCanvas.height);
        }
    };

    socket.onclose = () => {
        setTimeout(connectWebSocket, 3000);
    };
}

// Modal Handlers
function openEnrollModal() {
    document.getElementById('enrollModal').classList.add('active');
    fetch('/api/employees')
        .then(r => r.json())
        .then(d => {
            const count = (d.employees || []).length;
            const input = document.getElementById('modalEmpId');
            if (input && !input.value) input.value = `EMP${String(count + 1).padStart(3, '0')}`;
        });
}

function closeEnrollModal() {
    document.getElementById('enrollModal').classList.remove('active');
}

async function submitFaceEnrollment(e) {
    e.preventDefault();
    const btn = document.getElementById('btn-submit-enroll');
    const feedback = document.getElementById('modal-feedback');
    const emp_id = document.getElementById('modalEmpId').value.trim();
    const name = document.getElementById('modalName').value.trim();
    const role = document.getElementById('modalRole').value.trim();
    const workstation = document.getElementById('modalWorkstation').value.trim();

    const image_base64 = captureDashFrameBase64();
    if (!image_base64) {
        feedback.style.display = 'block';
        feedback.style.background = 'rgba(239,68,68,0.2)';
        feedback.style.color = '#f87171';
        feedback.textContent = 'Camera not ready. Make sure your camera is active on the dashboard.';
        return;
    }

    btn.disabled = true;
    btn.textContent = 'Extracting SFace Embedding...';

    try {
        const resp = await fetch('/api/kiosk/register-face', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                emp_id,
                name,
                role,
                department: 'General',
                workstation,
                image_base64
            })
        });

        const data = await resp.json();
        if (data.success) {
            feedback.style.display = 'block';
            feedback.style.background = 'rgba(16,185,129,0.2)';
            feedback.style.color = '#34d399';
            feedback.textContent = `Successfully enrolled ${name} (${role})! 128-D SFace embedding saved.`;
            fetchEnrolledFaces();
            fetchDashboardData();
            setTimeout(() => { closeEnrollModal(); feedback.style.display = 'none'; }, 1800);
        } else {
            feedback.style.display = 'block';
            feedback.style.background = 'rgba(239,68,68,0.2)';
            feedback.style.color = '#f87171';
            feedback.textContent = `${data.error || 'Failed to detect face'}`;
        }
    } catch (err) {
        feedback.style.display = 'block';
        feedback.style.background = 'rgba(239,68,68,0.2)';
        feedback.style.color = '#f87171';
        feedback.textContent = `Network error: ${err}`;
    } finally {
        btn.disabled = false;
        btn.textContent = 'Capture & Register Face';
    }
}

let isSessionPaused = false;

function updateSessionPauseUI(paused) {
    isSessionPaused = Boolean(paused);
    const btn = document.getElementById('header-btn-pause-session');
    if (!btn) return;
    if (isSessionPaused) {
        btn.textContent = 'Resume Session';
        btn.style.background = '#2563eb';
        btn.title = 'Session recording is paused (excluded from email). Click to resume.';
    } else {
        btn.textContent = 'Pause Session';
        btn.style.background = '#f59e0b';
        btn.title = 'Pause session recording without ending or emailing';
    }
}

async function toggleSessionPause() {
    const btn = document.getElementById('header-btn-pause-session');
    if (btn) btn.disabled = true;
    try {
        const res = await fetch('/api/session/pause', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ paused: !isSessionPaused })
        });
        const data = await res.json();
        if (data.success) {
            updateSessionPauseUI(data.paused);
        }
    } catch (err) {
        alert('Failed to update session pause state: ' + err.message);
    } finally {
        if (btn) btn.disabled = false;
    }
}

// Reset active monitoring session timing
async function endSessionAndEmail() {
    const loggedInEmail = (window.ADMIN_EMAIL || '').trim();
    const recipient = loggedInEmail
        ? loggedInEmail
        : prompt('Enter recipient email (or sign in with Google via Firebase):', '');
    if (!recipient) return;

    if (isDashCVActive) {
        await toggleDashCV();
    }

    const modeSelect = document.getElementById('dash-cam-mode-select');
    const activeSessionType = (modeSelect && modeSelect.value === 'cctv') ? 'cctv' : 'workstation';

    try {
        const res = await fetch('/api/session/end', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                recipient_email: recipient.trim(),
                session_type: activeSessionType
            })
        });
        const data = await res.json();
        if (data.success) {
            if (data.summary && typeof updateDashboardUI === 'function') {
                updateDashboardUI(data.summary);
            }
            const emailRes = data.email_result || {};
            if (emailRes.sent) {
                alert(`Session ended! Report emailed to ${emailRes.recipient} and local session data cleared.`);
            } else {
                alert(`Session ended & local data cleared.\nEmail not sent: ${emailRes.error || 'Add RESEND_API_KEY in .env'}`);
            }
        }
    } catch (err) {
        alert('Failed to end session: ' + err.message);
    }
}

async function resetMonitoringSession() {
    if (!confirm("Reset the current monitoring session? All timers will restart from 0.0h.")) return;
    try {
        const res = await fetch('/api/session/reset', { method: 'POST' });
        if (res.ok) {
            const data = await res.json();
            if (data.summary) {
                updateDashboardUI(data.summary);
            }
        }
    } catch (err) {
        console.error("Session reset error:", err);
    }
}

async function loadDashAlertConfig() {
    try {
        const res = await fetch('/api/cctv/alerts/config');
        if (!res.ok) return;
        const payload = await res.json();
        const cfg = payload.config || {};
        const enabledEl = document.getElementById('dash-alert-enabled');
        const cooldownEl = document.getElementById('dash-alert-cooldown');
        const emailEl = document.getElementById('dash-alert-email');
        const statusEl = document.getElementById('dash-alert-status');
        if (enabledEl) enabledEl.checked = Boolean(cfg.enabled);
        if (cooldownEl && cfg.cooldown_sec) cooldownEl.value = String(cfg.cooldown_sec);
        const resolvedEmail = (cfg.recipient_email || window.ADMIN_EMAIL || '').trim();
        if (emailEl && resolvedEmail && !emailEl.value) emailEl.value = resolvedEmail;
        const selected = new Set(cfg.events || []);
        document.querySelectorAll('.dash-alert-event').forEach(cb => {
            cb.checked = selected.has(cb.value);
        });
        if (statusEl) {
            statusEl.textContent = cfg.enabled
                ? (resolvedEmail ? `Active -> ${resolvedEmail}` : 'Active (Enter email)')
                : 'Off';
            statusEl.style.color = cfg.enabled ? '#059669' : '#64748b';
        }
    } catch (err) {
        console.warn('Could not load workstation alert config:', err);
    }
}

async function saveDashAlertConfig() {
    const enabledEl = document.getElementById('dash-alert-enabled');
    const cooldownEl = document.getElementById('dash-alert-cooldown');
    const emailEl = document.getElementById('dash-alert-email');
    const statusEl = document.getElementById('dash-alert-status');
    const events = Array.from(document.querySelectorAll('.dash-alert-event:checked')).map(cb => cb.value);
    const recipient = (emailEl ? emailEl.value : '').trim() || (window.ADMIN_EMAIL || '').trim();
    try {
        const res = await fetch('/api/cctv/alerts/config', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                enabled: Boolean(enabledEl && enabledEl.checked),
                events: events,
                cooldown_sec: Number(cooldownEl ? cooldownEl.value : 15),
                recipient_email: recipient
            })
        });
        if (res.ok) {
            const payload = await res.json();
            const cfg = payload.config || {};
            const targetEmail = (cfg.recipient_email || recipient || '').trim();
            if (statusEl) {
                statusEl.textContent = cfg.enabled
                    ? (targetEmail ? `Active -> ${targetEmail}` : 'Active (Enter email)')
                    : 'Off';
                statusEl.style.color = cfg.enabled ? '#059669' : '#64748b';
            }
        }
    } catch (err) {
        console.warn('Could not save workstation alert config:', err);
    }
}

// Initial Run
window.addEventListener('DOMContentLoaded', () => {
    initDashboardCamera();
    fetchDashboardData();
    fetchEnrolledFaces();
    loadDashAlertConfig();
    connectWebSocket();
    setInterval(fetchDashboardData, 5000);
});
