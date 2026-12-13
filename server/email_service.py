"""
SmartWork AI - Session Summary Email Service
Sends ephemeral session focus/not-focus reports directly to the admin's email
when a monitoring session ends, so no per-person activity history needs to be stored locally.
"""

import os
import base64
import datetime
import smtplib
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from typing import Dict, List, Optional
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _resolve_report_mode(summary: Dict, cctv_summary: Optional[Dict], report_mode: str = "auto") -> str:
    mode = (report_mode or "auto").strip().lower()
    if mode in ("cctv", "workstation", "both"):
        return mode
    has_cctv = bool(cctv_summary and cctv_summary.get("frames", 0) > 0)
    has_ws = (
        any(
            e.get("work_minutes", 0) > 0 or e.get("not_focus_minutes", 0) > 0
            for e in summary.get("leaderboard", [])
        )
        or float(summary.get("total_monitored_seconds", 0) or 0) > 0
        or summary.get("total_monitored_hours", "0.0h") != "0.0h"
    )
    if has_cctv and has_ws:
        return "both"
    if has_cctv:
        return "cctv"
    return "workstation"


def build_session_report_html(
    summary: Dict,
    session_end_iso: str,
    cctv_summary: Optional[Dict] = None,
    report_mode: str = "auto"
) -> str:
    mode = _resolve_report_mode(summary, cctv_summary, report_mode)
    totals = summary.get("activity_totals_hours", {})
    pcts = summary.get("percentages", {})
    leaderboard = summary.get("leaderboard", [])
    session_start = summary.get("session_start", "N/A")

    if mode == "cctv":
        title_text = "SmartWork AI — CCTV Session Activity Report"
    elif mode == "both":
        title_text = "SmartWork AI — Session Activity Report (Workstation & CCTV)"
    else:
        title_text = "SmartWork AI — Workstation Session Activity Report"

    cctv_html = ""
    if mode in ("cctv", "both"):
        frames = (cctv_summary or {}).get("frames", 0)
        if frames > 0:
            meta_bits = [f"{frames} frames analyzed"]
            dur_sec = (cctv_summary or {}).get("duration_sec", 0)
            if dur_sec and float(dur_sec) > 0:
                meta_bits.append(f"{float(dur_sec):.1f}s duration")
            max_people = (cctv_summary or {}).get("max_people", 0)
            if max_people:
                meta_bits.append(f"peak {max_people} tracked")
            interactions = (cctv_summary or {}).get("interactions", 0)
            if interactions:
                meta_bits.append(f"{interactions} interaction events")
            meta_str = " &nbsp;|&nbsp; ".join(meta_bits)

            cat_colors = {
                "Screen-facing": "#15803d",
                "Reading / Writing": "#2563eb",
                "Dialogue / Conversing": "#db2777",
                "Looking Away / Idle": "#d97706",
                "Phone Usage": "#dc2626",
                "Desk Activity (Other)": "#7c3aed",
            }
            dyn_cats = (cctv_summary or {}).get("categories") or {}
            if dyn_cats:
                cards_html = "".join(
                    f"""
                    <div style="background:#fff;padding:12px 16px;border-radius:8px;border:1px solid #e2e8f0;min-width:140px;flex:1;">
                        <div style="font-size:12px;color:#64748b;">{label}</div>
                        <div style="font-size:18px;font-weight:700;color:{cat_colors.get(label, '#334155')};">{pct}%</div>
                    </div>
                    """
                    for label, pct in dyn_cats.items()
                )
            else:
                cards_html = f"""
                    <div style="background:#fff;padding:12px 16px;border-radius:8px;border:1px solid #e2e8f0;min-width:140px;flex:1;">
                        <div style="font-size:12px;color:#64748b;">Screen-facing (Working)</div>
                        <div style="font-size:18px;font-weight:700;color:#15803d;">{cctv_summary.get('working_pct', 0)}%</div>
                    </div>
                    <div style="background:#fff;padding:12px 16px;border-radius:8px;border:1px solid #e2e8f0;min-width:140px;flex:1;">
                        <div style="font-size:12px;color:#64748b;">Looking Away / Idle</div>
                        <div style="font-size:18px;font-weight:700;color:#d97706;">{cctv_summary.get('idle_pct', 0)}%</div>
                    </div>
                    <div style="background:#fff;padding:12px 16px;border-radius:8px;border:1px solid #e2e8f0;min-width:140px;flex:1;">
                        <div style="font-size:12px;color:#64748b;">Dialogue / Conversing</div>
                        <div style="font-size:18px;font-weight:700;color:#db2777;">{cctv_summary.get('conversing_pct', 0)}%</div>
                    </div>
                    <div style="background:#fff;padding:12px 16px;border-radius:8px;border:1px solid #e2e8f0;min-width:140px;flex:1;">
                        <div style="font-size:12px;color:#64748b;">Phone Usage</div>
                        <div style="font-size:18px;font-weight:700;color:#dc2626;">{cctv_summary.get('phone_pct', 0)}%</div>
                    </div>
                """

            i3d_ref = (cctv_summary or {}).get("i3d_refinement") or {}
            i3d_html = ""
            if i3d_ref and i3d_ref.get("refined_windows", 0) > 0:
                i3d_cats = i3d_ref.get("categories") or {}
                i3d_pills = " &nbsp;|&nbsp; ".join(
                    f"<strong>{k}:</strong> {v}%" for k, v in i3d_cats.items()
                )
                i3d_html = f"""
                <div style="margin-top:12px;padding:10px 12px;background:#ffffff;border:1px solid #ddd6fe;border-radius:8px;font-size:12px;color:#334155;">
                    <div style="font-weight:700;color:#5b21b6;margin-bottom:4px;">
                        Post-Session 3D ConvNet Refinement ({i3d_ref.get('backbone', 'i3d_r50')})
                        &mdash; {i3d_ref.get('refined_windows', 0)} clip window(s) across {i3d_ref.get('tracks_analyzed', 0)} track(s)
                    </div>
                    <div>{i3d_pills}</div>
                </div>
                """

            cctv_html = f"""
            <div style="background:#faf5ff;border:1px solid #e9d5ff;border-radius:10px;padding:16px;margin-bottom:20px;">
                <div style="font-size:15px;font-weight:700;color:#4c1d95;margin-bottom:4px;">
                    CCTV Crowd Activity Distribution
                </div>
                <div style="font-size:12px;color:#6b21a8;margin-bottom:14px;">
                    {meta_str}
                </div>
                <div style="display:flex;gap:12px;flex-wrap:wrap;">
                    {cards_html}
                </div>
                {i3d_html}
            </div>
            """
        else:
            cctv_html = """
            <div style="background:#faf5ff;border:1px solid #e9d5ff;border-radius:10px;padding:16px;margin-bottom:20px;">
                <div style="font-size:15px;font-weight:700;color:#4c1d95;margin-bottom:4px;">
                    CCTV Crowd Activity Distribution
                </div>
                <div style="font-size:13px;color:#64748b;">
                    No CCTV frames were analyzed in this session.
                </div>
            </div>
            """

    workstation_html = ""
    if mode in ("workstation", "both"):
        rows_html = ""
        for emp in leaderboard:
            score = emp.get("productivity_score", 0)
            work_min = emp.get("work_minutes", 0.0)
            not_focus_min = emp.get("not_focus_minutes", 0.0)
            rows_html += f"""
            <tr>
                <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;font-weight:600;">{emp.get('name', 'Unknown')}</td>
                <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;">{emp.get('role', 'Team Member')}</td>
                <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;">{emp.get('workstation', 'WS-01')}</td>
                <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;color:#15803d;font-weight:600;">{work_min} min</td>
                <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;color:#b91c1c;font-weight:600;">{not_focus_min} min</td>
                <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;font-weight:700;">{score}%</td>
                <td style="padding:8px 12px;border-bottom:1px solid #e2e8f0;">{emp.get('status_tag', '')}</td>
            </tr>
            """

        if not rows_html:
            rows_html = '<tr><td colspan="7" style="padding:12px;text-align:center;color:#64748b;">No employee activity recorded in this session.</td></tr>'

        workstation_html = f"""
        <div style="display:flex;gap:12px;flex-wrap:wrap;margin-bottom:20px;">
            <div style="background:#fff;padding:12px 16px;border-radius:8px;border:1px solid #e2e8f0;min-width:140px;">
                <div style="font-size:12px;color:#64748b;">Screen-Facing (Focus)</div>
                <div style="font-size:18px;font-weight:700;color:#15803d;">{totals.get('Screen-facing (Working)', '0.0h')} ({pcts.get('Screen-facing (Working)', 0.0)}%)</div>
            </div>
            <div style="background:#fff;padding:12px 16px;border-radius:8px;border:1px solid #e2e8f0;min-width:140px;">
                <div style="font-size:12px;color:#64748b;">Looking Away / Idle</div>
                <div style="font-size:18px;font-weight:700;color:#d97706;">{totals.get('Looking Away (Not Engaged)', '0.0h')} ({pcts.get('Looking Away (Not Engaged)', 0.0)}%)</div>
            </div>
            <div style="background:#fff;padding:12px 16px;border-radius:8px;border:1px solid #e2e8f0;min-width:140px;">
                <div style="font-size:12px;color:#64748b;">Dialogue / Conversing</div>
                <div style="font-size:18px;font-weight:700;color:#dc2626;">{totals.get('Possible Interaction (Dialogue)', '0.0h')} ({pcts.get('Possible Interaction (Dialogue)', 0.0)}%)</div>
            </div>
        </div>

        <table style="width:100%;border-collapse:collapse;background:#fff;border-radius:8px;overflow:hidden;border:1px solid #e2e8f0;font-size:13px;">
            <thead>
                <tr style="background:#eff6ff;text-align:left;color:#1e3a8a;">
                    <th style="padding:10px 12px;">Employee</th>
                    <th style="padding:10px 12px;">Role</th>
                    <th style="padding:10px 12px;">Workstation</th>
                    <th style="padding:10px 12px;">Focused</th>
                    <th style="padding:10px 12px;">Not Focused</th>
                    <th style="padding:10px 12px;">Focus Score</th>
                    <th style="padding:10px 12px;">Status</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
        """

    return f"""
    <div style="font-family:Inter,Arial,sans-serif;max-width:760px;margin:0 auto;color:#0f172a;background:#f8fafc;padding:24px;border-radius:12px;">
        <h2 style="margin:0 0 6px;color:#1e3a8a;">{title_text}</h2>
        <p style="margin:0 0 18px;color:#475569;font-size:14px;">
            Session Start: <strong>{session_start}</strong> &nbsp;|&nbsp; Session End: <strong>{session_end_iso}</strong>
        </p>

        {cctv_html}
        {workstation_html}

        <p style="margin-top:16px;font-size:12px;color:#64748b;">
            Privacy Note: Per-session focus/not-focus data has been cleared from local storage after generating this report. Only registered face embeddings remain stored locally.
        </p>
    </div>
    """


def send_session_report_email(
    summary: Dict,
    recipient_email: Optional[str] = None,
    gmail_access_token: Optional[str] = None,
    snapshots: Optional[List[Dict]] = None,
    cctv_summary: Optional[Dict] = None,
    report_mode: str = "auto"
) -> Dict:
    to_email = (recipient_email or os.getenv("ADMIN_EMAIL") or "").strip()
    if not to_email:
        return {"sent": False, "error": "No signed-in email address found. Please sign in with Google."}

    mode = _resolve_report_mode(summary, cctv_summary, report_mode)
    session_end_iso = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html_body = build_session_report_html(summary, session_end_iso, cctv_summary=cctv_summary, report_mode=mode)
    snap_list = snapshots or []
    if snap_list:
        html_body += (
            f'<p style="font-family:Inter,Arial,sans-serif;font-size:13px;color:#1e3a8a;margin-top:12px;">'
            f'📎 Attached: <strong>{len(snap_list)}</strong> periodic visible-screen snapshot(s) captured while Screen-facing.'
            f'</p>'
        )

    if mode == "cctv":
        subject = f"SmartWork AI — CCTV Session Report ({session_end_iso})"
    elif mode == "both":
        subject = f"SmartWork AI — Session Report (Workstation & CCTV) ({session_end_iso})"
    else:
        subject = f"SmartWork AI — Workstation Session Report ({session_end_iso})"

    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"] = to_email
    msg["To"] = to_email

    alt_part = MIMEMultipart("alternative")
    plain_lines = [f"SmartWork AI Session Report (Ended: {session_end_iso})"]
    if mode in ("cctv", "both"):
        frames = (cctv_summary or {}).get("frames", 0)
        plain_lines.append("")
        plain_lines.append(f"CCTV Crowd Activity ({frames} frames analyzed):")
        if frames > 0:
            dyn_cats = (cctv_summary or {}).get("categories") or {}
            if dyn_cats:
                plain_lines.append("- " + " | ".join(f"{k}: {v}%" for k, v in dyn_cats.items()))
            else:
                plain_lines.append(
                    f"- Screen-facing: {cctv_summary.get('working_pct', 0)}% | "
                    f"Looking Away / Idle: {cctv_summary.get('idle_pct', 0)}% | "
                    f"Dialogue / Conversing: {cctv_summary.get('conversing_pct', 0)}% | "
                    f"Phone Usage: {cctv_summary.get('phone_pct', 0)}%"
                )
            i3d_ref = (cctv_summary or {}).get("i3d_refinement") or {}
            if i3d_ref and i3d_ref.get("refined_windows", 0) > 0:
                i3d_cats = i3d_ref.get("categories") or {}
                plain_lines.append(
                    f"  Post-Session I3D ({i3d_ref.get('backbone', 'i3d_r50')}, "
                    f"{i3d_ref.get('refined_windows', 0)} windows): "
                    + " | ".join(f"{k}: {v}%" for k, v in i3d_cats.items())
                )
        else:
            plain_lines.append("- No CCTV frames were analyzed in this session.")
    if mode in ("workstation", "both"):
        plain_lines.append("")
        plain_lines.append(f"Workstation Total Monitored: {summary.get('total_monitored_hours', '0.0h')}")
        for emp in summary.get("leaderboard", []):
            plain_lines.append(
                f"- {emp.get('name')}: Focused {emp.get('work_minutes', 0)} min | "
                f"Not Focused {emp.get('not_focus_minutes', 0)} min | Score {emp.get('productivity_score', 0)}%"
            )
    if snap_list:
        plain_lines.append(f"\nAttached: {len(snap_list)} periodic visible-screen snapshot(s).")

    alt_part.attach(MIMEText("\n".join(plain_lines), "plain"))
    alt_part.attach(MIMEText(html_body, "html"))
    msg.attach(alt_part)

    for snap in snap_list:
        img_bytes = snap.get("jpeg_bytes")
        if img_bytes:
            img_part = MIMEImage(img_bytes, _subtype="jpeg", name=snap.get("filename", "screen.jpg"))
            img_part.add_header("Content-Disposition", "attachment", filename=snap.get("filename", "screen.jpg"))
            msg.attach(img_part)

    return _deliver_email(
        to_email=to_email,
        subject=subject,
        html_body=html_body,
        msg=msg,
        snap_list=snap_list,
        gmail_access_token=gmail_access_token,
    )


def _deliver_email(
    to_email: str,
    subject: str,
    html_body: str,
    msg: MIMEMultipart,
    snap_list: Optional[List[Dict]] = None,
    gmail_access_token: Optional[str] = None,
) -> Dict:
    """Shared email delivery transport (Brevo -> Resend -> Gmail OAuth -> SMTP)."""
    snap_list = snap_list or []

    # 1. Preferred: Brevo API (free 300/day, sends to ANY signed-in Google email without a custom domain)
    brevo_api_key = os.getenv("BREVO_API_KEY", "").strip()
    brevo_sender = os.getenv("BREVO_SENDER_EMAIL", "").strip()
    if brevo_api_key and brevo_sender:
        try:
            attachments = []
            for snap in snap_list:
                if snap.get("jpeg_bytes"):
                    attachments.append({
                        "name": snap.get("filename", "screen.jpg"),
                        "content": base64.b64encode(snap["jpeg_bytes"]).decode("utf-8"),
                    })
            payload = {
                "sender": {"name": "SmartWork AI", "email": brevo_sender},
                "to": [{"email": to_email}],
                "subject": subject,
                "htmlContent": html_body,
            }
            if attachments:
                payload["attachment"] = attachments
            resp = requests.post(
                "https://api.brevo.com/v3/smtp/email",
                headers={
                    "api-key": brevo_api_key,
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=15,
            )
            if resp.status_code in (200, 201, 202):
                return {"sent": True, "recipient": to_email, "method": "brevo"}
            err_msg = resp.json().get("message", resp.text)
            return {"sent": False, "recipient": to_email, "error": f"Brevo API error ({resp.status_code}): {err_msg}"}
        except Exception as exc:
            return {"sent": False, "recipient": to_email, "error": f"Brevo request failed: {exc}"}

    # 2. Resend API (app sends TO the signed-in user; no Gmail password or OAuth warning)
    resend_api_key = os.getenv("RESEND_API_KEY", "").strip()
    resend_from = os.getenv("RESEND_FROM", "SmartWork AI <onboarding@resend.dev>").strip()
    if resend_api_key:
        try:
            attachments = []
            for snap in snap_list:
                if snap.get("jpeg_bytes"):
                    attachments.append({
                        "filename": snap.get("filename", "screen.jpg"),
                        "content": base64.b64encode(snap["jpeg_bytes"]).decode("utf-8"),
                    })
            payload = {
                "from": resend_from,
                "to": [to_email],
                "subject": subject,
                "html": html_body,
            }
            if attachments:
                payload["attachments"] = attachments
            resp = requests.post(
                "https://api.resend.com/emails",
                headers={
                    "Authorization": f"Bearer {resend_api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=15,
            )
            if resp.status_code in (200, 201):
                return {"sent": True, "recipient": to_email, "method": "resend"}
            err_msg = resp.json().get("message", resp.text)
            return {"sent": False, "recipient": to_email, "error": f"Resend API error ({resp.status_code}): {err_msg}"}
        except Exception as exc:
            return {"sent": False, "recipient": to_email, "error": f"Resend request failed: {exc}"}

    # 2. Fallback: Gmail OAuth if token was provided
    if gmail_access_token:
        try:
            raw_b64 = base64.urlsafe_b64encode(msg.as_bytes()).decode("utf-8")
            resp = requests.post(
                "https://gmail.googleapis.com/gmail/v1/users/me/messages/send",
                headers={
                    "Authorization": f"Bearer {gmail_access_token}",
                    "Content-Type": "application/json",
                },
                json={"raw": raw_b64},
                timeout=15,
            )
            if resp.status_code in (200, 202):
                return {"sent": True, "recipient": to_email, "method": "gmail_oauth"}
            err_msg = resp.json().get("error", {}).get("message", resp.text)
            return {
                "sent": False,
                "recipient": to_email,
                "error": f"Gmail API error ({resp.status_code}): {err_msg}"
            }
        except Exception as exc:
            return {"sent": False, "recipient": to_email, "error": f"Gmail API request failed: {exc}"}

    # 2. Optional SMTP fallback only if explicitly configured
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_password = os.getenv("SMTP_PASSWORD", "").strip()
    smtp_from = (os.getenv("SMTP_FROM") or smtp_user).strip()
    if not smtp_user or not smtp_password:
        return {
            "sent": False,
            "recipient": to_email,
            "error": "Add SMTP_USER / SMTP_PASSWORD (or BREVO_API_KEY) in .env so the app can send the session report."
        }

    msg.replace_header("From", formataddr(("SmartWork AI", smtp_from)))
    server = None
    try:
        server = smtplib.SMTP(smtp_host, smtp_port, timeout=30)
        server.starttls()
        server.login(smtp_user, smtp_password)
        server.sendmail(smtp_from, [to_email], msg.as_string())
        try:
            server.quit()
        except Exception:
            try:
                server.close()
            except Exception:
                pass
        return {"sent": True, "recipient": to_email, "method": "smtp"}
    except Exception as exc:
        if server is not None:
            try:
                server.close()
            except Exception:
                pass
        return {"sent": False, "recipient": to_email, "error": str(exc)}


def send_cctv_alert_email(
    event_type: str,
    details: str,
    jpeg_bytes: Optional[bytes] = None,
    recipient_email: Optional[str] = None,
    gmail_access_token: Optional[str] = None,
    mode_title: str = "Live CCTV Event Alert",
) -> Dict:
    """Sends a live event alert email with an attached frame snapshot."""
    to_email = (recipient_email or os.getenv("ADMIN_EMAIL") or "").strip()
    if not to_email:
        return {"sent": False, "error": "No admin email configured for live alerts."}

    ts_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    subject = f"SmartWork AI Alert — {event_type} ({ts_str})"
    snap_list = []
    if jpeg_bytes:
        safe_slug = "".join(c if c.isalnum() else "_" for c in event_type.lower()).strip("_")
        snap_list.append({
            "filename": f"alert_{safe_slug}_{datetime.datetime.now().strftime('%H%M%S')}.jpg",
            "jpeg_bytes": jpeg_bytes,
        })

    html_body = f"""
    <div style="font-family:Inter,Arial,sans-serif;max-width:640px;margin:0 auto;padding:20px;border:1px solid #e2e8f0;border-radius:12px;background:#ffffff;">
        <div style="display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #e2e8f0;padding-bottom:12px;margin-bottom:14px;">
            <h2 style="margin:0;color:#1e1b4b;font-size:18px;">SmartWork AI — {mode_title}</h2>
            <span style="background:#fee2e2;color:#b91c1c;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:700;">{event_type}</span>
        </div>
        <p style="margin:0 0 10px;color:#334155;font-size:14px;"><strong>Detected at:</strong> {ts_str}</p>
        <p style="margin:0 0 14px;color:#334155;font-size:14px;">{details}</p>
        <p style="margin:0;color:#64748b;font-size:12px;">{"The captured frame snapshot is attached for immediate verification." if jpeg_bytes else "Real-time telemetry alert from Workstation Mode."}</p>
    </div>
    """
    plain_body = f"SmartWork AI — {mode_title}\nEvent: {event_type}\nTime: {ts_str}\nDetails: {details}\n"

    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"] = to_email
    msg["To"] = to_email
    alt_part = MIMEMultipart("alternative")
    alt_part.attach(MIMEText(plain_body, "plain"))
    alt_part.attach(MIMEText(html_body, "html"))
    msg.attach(alt_part)
    for snap in snap_list:
        img_part = MIMEImage(snap["jpeg_bytes"], _subtype="jpeg", name=snap["filename"])
        img_part.add_header("Content-Disposition", "attachment", filename=snap["filename"])
        msg.attach(img_part)

    return _deliver_email(
        to_email=to_email,
        subject=subject,
        html_body=html_body,
        msg=msg,
        snap_list=snap_list,
        gmail_access_token=gmail_access_token,
    )
