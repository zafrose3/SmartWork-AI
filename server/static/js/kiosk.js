// SmartWork AI — Kiosk Client Controller (Omnidirectional Face Registration Terminal)

let videoEl = null;
let canvasEl = null;
let canvasCtx = null;
let mediaStream = null;

// Multi-Angle Registration Configuration
const ANGLES = ['front', 'left', 'right', 'top', 'bottom'];
const ANGLE_CONFIG = {
    front: {
        name: 'Front',
        label: 'Front (1/5)',
        icon: '1',
        title: 'Step 1/5: Face Camera Directly',
        desc: 'Look straight into the lens with a neutral expression.',
        hud: 'Step 1: Look straight ahead at the camera',
        overlayHint: 'LOOK STRAIGHT'
    },
    left: {
        name: 'Left Profile',
        label: 'Left (2/5)',
        icon: 'L',
        title: 'Step 2/5: Turn Head to the LEFT',
        desc: 'Turn your head about 30°–45° to your left side.',
        hud: 'Step 2: Turn your face towards the LEFT',
        overlayHint: 'TURN HEAD LEFT'
    },
    right: {
        name: 'Right Profile',
        label: 'Right (3/5)',
        icon: 'R',
        title: 'Step 3/5: Turn Head to the RIGHT',
        desc: 'Turn your head about 30°–45° to your right side.',
        hud: 'Step 3: Turn your face towards the RIGHT',
        overlayHint: 'TURN HEAD RIGHT'
    },
    top: {
        name: 'Tilt Up',
        label: 'Tilt Up (4/5)',
        icon: 'U',
        title: 'Step 4/5: Tilt Head UPWARDS',
        desc: 'Tilt your chin slightly up towards the ceiling.',
        hud: 'Step 4: Tilt your face UPWARDS',
        overlayHint: 'TILT FACE UP'
    },
    bottom: {
        name: 'Tilt Down',
        label: 'Tilt Down (5/5)',
        icon: 'D',
        title: 'Step 5/5: Tilt Head DOWNWARDS',
        desc: 'Tilt your chin slightly down towards the desk/keyboard.',
        hud: 'Step 5: Tilt your face DOWNWARDS',
        overlayHint: 'TILT FACE DOWN'
    }
};

let currentAngle = 'front';
let capturedAngles = {
    front: null,
    left: null,
    right: null,
    top: null,
    bottom: null
};

// Initialize on page load
window.addEventListener('DOMContentLoaded', async () => {
    videoEl = document.getElementById('webcam-video');
    canvasEl = document.getElementById('overlay-canvas');
    if (canvasEl) {
        canvasCtx = canvasEl.getContext('2d');
    }

    await initCamera();
    generateNextEmpId();
    updateAngleUI();
    fetchKioskRoster();

    // Workstation dropdown change handler
    const wsSelect = document.getElementById('kiosk-workstation-select');
    const wsInput = document.getElementById('reg-workstation');
    if (wsSelect && wsInput) {
        wsSelect.addEventListener('change', (e) => {
            wsInput.value = e.target.value;
        });
    }
});

async function initCamera() {
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: 'user'
            },
            audio: false
        });
        if (videoEl) {
            videoEl.srcObject = mediaStream;

            videoEl.onloadedmetadata = () => {
                if (canvasEl) {
                    canvasEl.width = videoEl.videoWidth || 640;
                    canvasEl.height = videoEl.videoHeight || 480;
                }
                drawIdleOverlay();
            };
        }

        const statusText = document.getElementById('camera-status-text');
        const dot = document.getElementById('camera-dot');
        if (statusText) statusText.textContent = 'Camera Active';
        if (dot) dot.style.background = '#10b981';
    } catch (err) {
        console.error("Camera access failed:", err);
        const statusText = document.getElementById('camera-status-text');
        const dot = document.getElementById('camera-dot');
        if (statusText) statusText.textContent = 'Camera Unavailable';
        if (dot) dot.style.background = '#ef4444';
        showFeedback('reg-feedback', 'Camera permission denied or camera not found. Please allow webcam access in browser.', false);
    }
}

// Select an active angle to preview or retake
function selectAngle(angle) {
    if (!ANGLES.includes(angle)) return;
    currentAngle = angle;
    updateAngleUI();
}

function updateAngleUI() {
    const config = ANGLE_CONFIG[currentAngle];

    // Update Chips active highlight
    ANGLES.forEach(a => {
        const chip = document.getElementById(`chip-${a}`);
        const statusSpan = document.getElementById(`status-${a}`);
        if (!chip || !statusSpan) return;

        chip.classList.toggle('active', a === currentAngle);
        if (capturedAngles[a]) {
            chip.classList.add('captured');
            statusSpan.textContent = 'Saved';
        } else if (a === currentAngle) {
            chip.classList.remove('captured');
            statusSpan.textContent = 'Current';
        } else {
            chip.classList.remove('captured');
            statusSpan.textContent = 'Pending';
        }
    });

    // Update Directive Banner
    const directiveTitle = document.getElementById('directive-title');
    const directiveDesc = document.getElementById('directive-desc');
    const directiveIcon = document.getElementById('directive-icon');
    const snapLabel = document.getElementById('snap-angle-label');

    if (directiveTitle) directiveTitle.textContent = config.title;
    if (directiveDesc) directiveDesc.textContent = config.desc;
    if (directiveIcon) directiveIcon.textContent = config.icon;
    if (snapLabel) snapLabel.textContent = config.label;

    // Update Bottom HUD Text
    const bottomHud = document.querySelector('.camera-hud-bottom span');
    if (bottomHud) {
        bottomHud.textContent = config.hud;
    }

    // Update count badge
    updateProgressBadge();
}

function updateProgressBadge() {
    const capturedCount = Object.values(capturedAngles).filter(v => v !== null).length;
    const badge = document.getElementById('angle-progress-badge');
    if (badge) {
        badge.textContent = `${capturedCount} / 5 Captured`;
        if (capturedCount === 5) {
            badge.style.background = '#ecfdf5';
            badge.style.color = '#059669';
            badge.style.borderColor = '#a7f3d0';
        } else {
            badge.style.background = '#eff6ff';
            badge.style.color = '#2563eb';
            badge.style.borderColor = '#bfdbfe';
        }
    }
}

// Capture current angle and advance to next pending
function snapCurrentAngle() {
    if (!videoEl || videoEl.readyState < 2) {
        showFeedback('reg-feedback', 'Camera not ready. Please wait a moment.', false);
        return;
    }

    const b64 = captureFrameBase64();
    if (!b64) {
        showFeedback('reg-feedback', 'Failed to capture frame from webcam.', false);
        return;
    }

    capturedAngles[currentAngle] = b64;
    flashCameraBorder('#10b981');

    // Auto-advance to the next uncaptured angle
    const nextUncaptured = ANGLES.find(a => !capturedAngles[a]);
    if (nextUncaptured) {
        currentAngle = nextUncaptured;
    }
    updateAngleUI();
}

// Reset all captured angle snapshots
function resetCapturedAngles() {
    ANGLES.forEach(a => {
        capturedAngles[a] = null;
    });
    currentAngle = 'front';
    updateAngleUI();
    showFeedback('reg-feedback', 'Reset all angle captures. Please follow steps 1 to 5.', true);
}

// Draw dynamic overlay on video feed
function drawIdleOverlay() {
    if (!canvasCtx || !canvasEl) return;
    canvasCtx.clearRect(0, 0, canvasEl.width, canvasEl.height);
    const w = canvasEl.width;
    const h = canvasEl.height;
    const config = ANGLE_CONFIG[currentAngle] || ANGLE_CONFIG.front;

    canvasCtx.save();

    // Center oval for face positioning
    const isCaptured = !!capturedAngles[currentAngle];
    canvasCtx.strokeStyle = isCaptured ? 'rgba(16, 185, 129, 0.75)' : 'rgba(59, 130, 246, 0.65)';
    canvasCtx.lineWidth = 2.5;
    canvasCtx.setLineDash([8, 8]);
    canvasCtx.beginPath();
    canvasCtx.ellipse(w / 2, h / 2, w * 0.22, h * 0.32, 0, 0, 2 * Math.PI);
    canvasCtx.stroke();

    // Subtle corner markers
    const cx = w / 2;
    const cy = h / 2;
    const rx = w * 0.26;
    const ry = h * 0.36;

    canvasCtx.setLineDash([]);
    canvasCtx.strokeStyle = isCaptured ? '#10b981' : '#3b82f6';
    canvasCtx.lineWidth = 3;

    // Corner brackets
    canvasCtx.beginPath();
    canvasCtx.moveTo(cx - rx, cy - ry + 20);
    canvasCtx.lineTo(cx - rx, cy - ry);
    canvasCtx.lineTo(cx - rx + 20, cy - ry);
    canvasCtx.stroke();

    canvasCtx.beginPath();
    canvasCtx.moveTo(cx + rx - 20, cy - ry);
    canvasCtx.lineTo(cx + rx, cy - ry);
    canvasCtx.lineTo(cx + rx, cy - ry + 20);
    canvasCtx.stroke();

    canvasCtx.beginPath();
    canvasCtx.moveTo(cx - rx, cy + ry - 20);
    canvasCtx.lineTo(cx - rx, cy + ry);
    canvasCtx.lineTo(cx - rx + 20, cy + ry);
    canvasCtx.stroke();

    canvasCtx.beginPath();
    canvasCtx.moveTo(cx + rx - 20, cy + ry);
    canvasCtx.lineTo(cx + rx, cy + ry);
    canvasCtx.lineTo(cx + rx, cy + ry - 20);
    canvasCtx.stroke();

    // Draw active guidance badge on overlay
    canvasCtx.font = 'bold 15px Inter, sans-serif';
    canvasCtx.fillStyle = '#ffffff';
    canvasCtx.textAlign = 'center';

    const pillText = isCaptured ? `${config.name} Saved` : config.overlayHint;
    const textWidth = canvasCtx.measureText(pillText).width;
    const pillY = cy - ry - 20;

    canvasCtx.fillStyle = isCaptured ? 'rgba(5, 150, 105, 0.85)' : 'rgba(37, 99, 235, 0.85)';
    canvasCtx.beginPath();
    canvasCtx.roundRect(cx - (textWidth / 2) - 14, pillY - 18, textWidth + 28, 28, 14);
    canvasCtx.fill();

    canvasCtx.fillStyle = '#ffffff';
    canvasCtx.fillText(pillText, cx, pillY);

    canvasCtx.restore();

    requestAnimationFrame(drawIdleOverlay);
}

// Capture current video frame as base64 JPEG
function captureFrameBase64() {
    if (!videoEl) return '';
    const offscreen = document.createElement('canvas');
    offscreen.width = videoEl.videoWidth || 640;
    offscreen.height = videoEl.videoHeight || 480;
    const ctx = offscreen.getContext('2d');
    ctx.drawImage(videoEl, 0, 0, offscreen.width, offscreen.height);
    return offscreen.toDataURL('image/jpeg', 0.85);
}

// Auto-generate employee ID
async function generateNextEmpId() {
    try {
        const res = await fetch('/api/employees');
        if (res.ok) {
            const data = await res.json();
            const employees = data.employees || [];
            let maxNum = 0;
            employees.forEach(emp => {
                const match = (emp.emp_id || '').match(/EMP(\d+)/i);
                if (match) {
                    const n = parseInt(match[1], 10);
                    if (n > maxNum) maxNum = n;
                }
            });
            const nextId = `EMP${String(maxNum + 1).padStart(3, '0')}`;
            const empIdInput = document.getElementById('reg-emp-id');
            if (empIdInput) {
                empIdInput.value = nextId;
            }
        }
    } catch (err) {
        console.warn("Could not auto-generate next EMP ID:", err);
    }
}

// Multi-Angle Face Registration Submission
async function submitFaceRegistration(e) {
    e.preventDefault();
    const btn = document.getElementById('btn-reg-capture');
    const emp_id = document.getElementById('reg-emp-id').value.trim();
    const name = document.getElementById('reg-name').value.trim();
    const role = document.getElementById('reg-role').value.trim();
    const department = document.getElementById('reg-dept').value.trim();
    const workstation = document.getElementById('reg-workstation').value.trim();

    if (!videoEl || videoEl.readyState < 2) {
        showFeedback('reg-feedback', 'Camera not ready. Please wait a moment.', false);
        return;
    }

    // If user hasn't snapped front angle yet, automatically snap current frame as front
    if (!capturedAngles.front) {
        capturedAngles.front = captureFrameBase64();
        updateAngleUI();
    }

    // Collect all valid captured images
    const imagesPayload = {};
    for (const [angle, b64] of Object.entries(capturedAngles)) {
        if (b64) {
            imagesPayload[angle] = b64;
        }
    }

    const angleCount = Object.keys(imagesPayload).length;
    btn.disabled = true;
    btn.textContent = `Analyzing ${angleCount} Angles with YuNet & SFace...`;

    try {
        const resp = await fetch('/api/kiosk/register-face', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                emp_id,
                name,
                role,
                department,
                workstation,
                images: imagesPayload,
                image_base64: capturedAngles.front
            })
        });

        const data = await resp.json();
        if (resp.ok && data.success) {
            const anglesList = (data.angles_enrolled || Object.keys(imagesPayload)).join(', ');
            showFeedback(
                'reg-feedback',
                `Successfully enrolled ${name} (${role}) at ${workstation} across angles: [${anglesList}]. Biometric embeddings stored in SQLite.`,
                true
            );
            flashCameraBorder('#10b981');

            // Reset name, role, and angles for next registration
            document.getElementById('reg-name').value = '';
            document.getElementById('reg-role').value = '';
            resetCapturedAngles();
            generateNextEmpId();
            fetchKioskRoster();
        } else if (data.duplicate && data.matched_emp_id) {
            const feedbackEl = document.getElementById('reg-feedback');
            if (feedbackEl) {
                feedbackEl.className = 'feedback-banner feedback-error';
                feedbackEl.style.display = 'block';
                feedbackEl.innerHTML = `
                    <div style="font-weight: 700; margin-bottom: 6px;">Duplicate Face Detected</div>
                    <div style="margin-bottom: 10px; font-size: 0.82rem; line-height: 1.4;">
                        This face is already registered as <strong>${escapeHtml(data.matched_name)}</strong> (ID: <code>${data.matched_emp_id}</code> on ${data.matched_workstation}) with <strong>${data.similarity}%</strong> similarity.
                    </div>
                    <div style="display: flex; gap: 8px; align-items: center; background: rgba(255, 255, 255, 0.85); padding: 8px 12px; border-radius: 8px; border: 1px solid #fca5a5;">
                        <span style="font-size: 0.78rem; color: #7f1d1d; font-weight: 600;">Re-enrolling?</span>
                        <button type="button" onclick="deleteDuplicateAndReEnroll('${data.matched_emp_id}', '${escapeHtml(data.matched_name)}')" style="background: #dc2626; color: #ffffff; border: none; padding: 6px 14px; border-radius: 6px; font-weight: 700; font-size: 0.8rem; cursor: pointer;">
                            Delete Old '${escapeHtml(data.matched_name)}' (${data.matched_emp_id}) & Re-Register
                        </button>
                    </div>
                `;
            }
            flashCameraBorder('#ef4444');
        } else {
            showFeedback('reg-feedback', `${data.detail || data.error || 'Failed to detect face or register profile.'}`, false);
            flashCameraBorder('#ef4444');
        }
    } catch (err) {
        showFeedback('reg-feedback', `Network error: ${err}`, false);
        flashCameraBorder('#ef4444');
    } finally {
        btn.disabled = false;
        btn.textContent = 'Save & Register All Angles';
    }
}

// Quick action: Delete previous duplicate record and re-run registration immediately
async function deleteDuplicateAndReEnroll(matchedId, matchedName) {
    const confirmed = window.confirm(`Delete the previous profile for "${matchedName}" (${matchedId}) so you can re-register with your new photos?`);
    if (!confirmed) return;

    try {
        const resp = await fetch(`/api/employees/${encodeURIComponent(matchedId)}`, {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' }
        });
        const data = await resp.json();
        if (resp.ok && data.success) {
            showFeedback('reg-feedback', `Deleted previous profile for "${matchedName}". Now re-submitting registration...`, true);
            await fetchKioskRoster();
            // Automatically re-trigger registration
            const fakeEvent = { preventDefault: () => {} };
            setTimeout(() => {
                submitFaceRegistration(fakeEvent);
            }, 600);
        } else {
            showFeedback('reg-feedback', `Failed to delete duplicate profile: ${data.error}`, false);
        }
    } catch (err) {
        showFeedback('reg-feedback', `Network error deleting profile: ${err}`, false);
    }
}

// Toggle Kiosk Roster Drawer
function toggleKioskRoster() {
    const drawer = document.getElementById('kiosk-roster-drawer');
    if (!drawer) return;
    const isHidden = drawer.style.display === 'none';
    drawer.style.display = isHidden ? 'block' : 'none';
    if (isHidden) {
        fetchKioskRoster();
    }
}

// Fetch and render registered employees list in Kiosk
async function fetchKioskRoster() {
    const drawer = document.getElementById('kiosk-roster-drawer');
    const countEl = document.getElementById('kiosk-enrolled-count');
    try {
        const res = await fetch('/api/kiosk/enrolled');
        if (res.ok) {
            const data = await res.json();
            const enrolled = data.enrolled || [];
            if (countEl) countEl.textContent = enrolled.length;
            if (!drawer) return;

            if (enrolled.length === 0) {
                drawer.innerHTML = '<div style="padding: 10px; color: #64748b; font-size: 0.8rem; font-style: italic;">No employees currently enrolled in database.</div>';
                return;
            }

            drawer.innerHTML = enrolled.map(e => `
                <div style="display: flex; justify-content: space-between; align-items: center; padding: 7px 10px; border-bottom: 1px solid #e2e8f0; font-size: 0.82rem;">
                    <div>
                        <strong style="color: #0f172a;">${escapeHtml(e.name)}</strong>
                        <span style="color: #64748b; font-size: 0.74rem;">(${e.emp_id} • ${e.workstation})</span>
                    </div>
                    <button type="button" onclick="deleteEmployeeFromKiosk('${e.emp_id}', '${escapeHtml(e.name)}')" style="background: #fef2f2; border: 1px solid #fecaca; color: #dc2626; padding: 3px 8px; border-radius: 6px; font-weight: 700; font-size: 0.72rem; cursor: pointer;">
                        Delete
                    </button>
                </div>
            `).join('');
        }
    } catch (err) {
        if (drawer) drawer.innerHTML = `<div style="padding: 8px; color: #ef4444; font-size: 0.78rem;">Error loading roster: ${err}</div>`;
    }
}

// Delete employee directly from kiosk view
async function deleteEmployeeFromKiosk(empId, empName) {
    const confirmed = window.confirm(`Permanently delete employee "${empName}" (${empId}) from the system?`);
    if (!confirmed) return;

    try {
        const resp = await fetch(`/api/employees/${encodeURIComponent(empId)}`, {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' }
        });
        const data = await resp.json();
        if (resp.ok && data.success) {
            showFeedback('reg-feedback', `Successfully deleted "${empName}" (${empId}).`, true);
            await fetchKioskRoster();
            generateNextEmpId();
        } else {
            showFeedback('reg-feedback', `Failed to delete: ${data.error}`, false);
        }
    } catch (err) {
        showFeedback('reg-feedback', `Network error: ${err}`, false);
    }
}

function flashCameraBorder(color) {
    const container = document.querySelector('.camera-container');
    if (!container) return;
    container.style.borderColor = color;
    setTimeout(() => {
        container.style.borderColor = '#ffffff';
    }, 1500);
}

function showFeedback(elId, msg, isSuccess) {
    const el = document.getElementById(elId);
    if (!el) return;
    el.textContent = msg;
    el.className = `feedback-banner ${isSuccess ? 'feedback-success' : 'feedback-error'}`;
    el.style.display = 'block';
    setTimeout(() => {
        el.style.display = 'none';
    }, 8000);
}

function escapeHtml(str) {
    if (!str) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}
