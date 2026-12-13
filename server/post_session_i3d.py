"""
SmartWork AI - Post-Session I3D Activity Refinement Module
Runs offline/post-session RGB 3D ConvNet (I3D R50) inference over saved per-track
16-32 frame padded person crops from `server/session_clips/<session_id>/` to refine
uncertain or desk-based live labels without using any facial recognition.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

TARGET_CLASSES = [
    "Screen-facing (Working)",
    "Reading / Writing (Offline)",
    "Phone Usage",
    "Idle / Slouching",
    "Talking / Dialogue",
]

# Verified Kinetics-400 class indices (0-indexed) mapped to our 5 target classes
# Used when running pretrained Kinetics-400 weights (i3d_r50 or r3d_18) without a custom 5-class checkpoint.
KINETICS_CLASS_GROUPS: Dict[str, List[int]] = {
    "Screen-facing (Working)": [373],               # using computer
    "Reading / Writing (Offline)": [264, 265, 396, 98, 133],  # reading book, reading newspaper, writing, drawing, folding paper
    "Phone Usage": [355],                           # texting
    "Idle / Slouching": [397, 333, 351, 289],       # yawning, stretching arm, tapping pen, shaking head
    "Talking / Dialogue": [180, 2, 303],            # laughing, answering questions, sign language interpreting
}

IMAGENET_MEAN = np.array([0.45, 0.45, 0.45], dtype=np.float32)
IMAGENET_STD = np.array([0.225, 0.225, 0.225], dtype=np.float32)


class PostSessionI3DRefiner:
    """
    Loads a pretrained RGB I3D backbone (i3d_r50 via pytorchvideo, or torchvision r3d_18 fallback)
    and refines per-track 16-32 frame padded crops from a completed CCTV session.
    """

    def __init__(
        self,
        clip_len: int = 16,
        batch_size: int = 8,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.clip_len = max(16, min(32, int(clip_len)))
        self.batch_size = max(1, int(batch_size))
        self.checkpoint_path = checkpoint_path or os.getenv("I3D_CHECKPOINT_PATH") or None
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.backbone_name = "unknown"
        self.has_custom_head = False
        self.model = self._load_model()

    def _load_model(self) -> nn.Module:
        model: Optional[nn.Module] = None

        # 1. Preferred: Pretrained RGB I3D R50 from pytorchvideo
        try:
            model = torch.hub.load(
                "facebookresearch/pytorchvideo", "i3d_r50", pretrained=True
            )
            self.backbone_name = "i3d_r50 (pytorchvideo)"
        except Exception as exc:
            print(f"[I3D REFINER] pytorchvideo i3d_r50 unavailable ({exc}); using torchvision r3d_18 fallback.")

        # 2. Fallback: torchvision 3D ResNet (R3D-18)
        if model is None:
            from torchvision.models.video import R3D_18_Weights, r3d_18

            try:
                model = r3d_18(weights=R3D_18_Weights.DEFAULT)
                self.backbone_name = "r3d_18 (torchvision Kinetics-400)"
            except Exception:
                model = r3d_18(weights=None)
                self.backbone_name = "r3d_18 (uninitialized)"

        # If a fine-tuned 5-class checkpoint is provided, swap the classification head
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            self._replace_head(model, len(TARGET_CLASSES))
            state = torch.load(self.checkpoint_path, map_location=self.device)
            model.load_state_dict(state, strict=False)
            self.has_custom_head = True

        model.to(self.device)
        model.eval()
        return model

    @staticmethod
    def _replace_head(model: nn.Module, num_classes: int) -> None:
        if hasattr(model, "blocks") and len(model.blocks) > 0:
            head = model.blocks[-1]
            if hasattr(head, "proj") and isinstance(head.proj, nn.Linear):
                head.proj = nn.Linear(head.proj.in_features, num_classes)
                return
        if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
            model.fc = nn.Linear(model.fc.in_features, num_classes)

    @staticmethod
    def _load_clip_tensor(crop_paths: List[str], clip_len: int) -> Optional[torch.Tensor]:
        """
        Loads `clip_len` RGB frames from disk, normalizes them, and returns
        a tensor of shape (C, T, H, W) = (3, clip_len, 224, 224).
        """
        frames: List[np.ndarray] = []
        for path in crop_paths:
            if not os.path.exists(path):
                continue
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img.shape[0] != 224 or img.shape[1] != 224:
                img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
            img = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            frames.append(img)

        if not frames:
            return None

        while len(frames) < clip_len:
            frames.append(frames[-1])
        if len(frames) > clip_len:
            indices = np.linspace(0, len(frames) - 1, clip_len, dtype=int)
            frames = [frames[i] for i in indices]

        arr = np.stack(frames, axis=0)          # (T, H, W, C)
        arr = np.transpose(arr, (3, 0, 1, 2))   # (C, T, H, W)
        return torch.from_numpy(arr)

    def _predict_batch(
        self, batch_tensors: List[torch.Tensor], batch_meta: List[List[Dict]]
    ) -> List[Tuple[str, float]]:
        """
        Runs batched I3D forward pass and maps logits to our 5 target classes.
        """
        x = torch.stack(batch_tensors, dim=0).to(self.device)  # (B, 3, T, 224, 224)
        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        results: List[Tuple[str, float]] = []
        for idx, prob_vec in enumerate(probs):
            window_records = batch_meta[idx]
            if self.has_custom_head and prob_vec.shape[0] == len(TARGET_CLASSES):
                best_i = int(np.argmax(prob_vec))
                results.append((TARGET_CLASSES[best_i], float(prob_vec[best_i])))
                continue

            # Map Kinetics-400 probabilities into our 5 target classes + live object cues
            scores: Dict[str, float] = {}
            for cls_name, k_indices in KINETICS_CLASS_GROUPS.items():
                valid_idx = [k for k in k_indices if k < prob_vec.shape[0]]
                scores[cls_name] = float(np.max(prob_vec[valid_idx])) if valid_idx else 0.0

            n = max(1, len(window_records))
            screen_ratio = sum(1 for r in window_records if r.get("near_screen")) / n
            book_ratio = sum(1 for r in window_records if r.get("near_book")) / n
            phone_ratio = sum(1 for r in window_records if r.get("has_phone")) / n

            scores["Screen-facing (Working)"] += 0.45 * screen_ratio
            scores["Reading / Writing (Offline)"] += 0.45 * book_ratio
            scores["Phone Usage"] += 0.60 * phone_ratio

            # If no screen, no book, and no phone were detected, penalize screen-facing
            if screen_ratio == 0.0:
                scores["Screen-facing (Working)"] *= 0.25

            best_label = max(scores.items(), key=lambda kv: kv[1])[0]
            total_score = sum(scores.values()) + 1e-8
            conf = float(np.clip(scores[best_label] / total_score, 0.50, 0.96))
            results.append((best_label, round(conf, 3)))

        return results

    @staticmethod
    def _smooth_timeline(window_preds: List[Dict], smooth_k: int = 3) -> List[Dict]:
        """Majority-vote temporal smoothing over consecutive windows for one track."""
        if len(window_preds) <= 1:
            return window_preds
        half = smooth_k // 2
        smoothed = []
        for i, item in enumerate(window_preds):
            lo = max(0, i - half)
            hi = min(len(window_preds), i + half + 1)
            votes = Counter(w["refined_label"] for w in window_preds[lo:hi])
            top_label = votes.most_common(1)[0][0]
            updated = dict(item)
            updated["refined_label"] = top_label
            smoothed.append(updated)
        return smoothed

    def refine_session(self, session_dir: str, refine_all: bool = False) -> Dict:
        """
        Reads `metadata.jsonl` from `session_dir`, runs batched I3D inference on
        16-32 frame padded person-crop windows per `track_id`, smooths timelines,
        and writes `refined_summary.json` (no facial recognition used).
        """
        meta_path = os.path.join(session_dir, "metadata.jsonl")
        if not os.path.exists(meta_path):
            return {"error": f"metadata.jsonl not found in {session_dir}", "tracks": {}}

        by_track: Dict[int, List[Dict]] = defaultdict(list)
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    by_track[int(rec["track_id"])].append(rec)
                except Exception:
                    continue

        pending_tensors: List[torch.Tensor] = []
        pending_meta: List[List[Dict]] = []
        pending_keys: List[Tuple[int, int]] = []
        raw_timelines: Dict[int, List[Dict]] = defaultdict(list)

        stride = max(4, self.clip_len // 2)

        for tid, records in sorted(by_track.items()):
            records.sort(key=lambda r: r.get("frame_idx", 0))
            if not records:
                continue

            for start in range(0, len(records), stride):
                window = records[start : start + self.clip_len]
                if len(window) < 4:
                    continue

                has_uncertain = any(
                    r.get("needs_refinement") or "Uncertain" in r.get("live_label", "") or "Book" in r.get("live_label", "")
                    for r in window
                )
                w_idx = len(raw_timelines[tid])
                live_majority = Counter(r.get("live_label", "Uncertain / Desk Activity") for r in window).most_common(1)[0][0]

                entry = {
                    "window_index": w_idx,
                    "start_frame": window[0].get("frame_idx"),
                    "end_frame": window[-1].get("frame_idx"),
                    "start_ts": window[0].get("timestamp"),
                    "end_ts": window[-1].get("timestamp"),
                    "live_majority_label": live_majority,
                    "refined_label": live_majority,
                    "confidence": round(float(np.mean([r.get("confidence", 0.6) for r in window])), 3),
                    "i3d_refined": False,
                }
                raw_timelines[tid].append(entry)

                if refine_all or has_uncertain:
                    crop_paths = [os.path.join(session_dir, r["crop_path"]) for r in window]
                    tensor = self._load_clip_tensor(crop_paths, self.clip_len)
                    if tensor is not None:
                        pending_tensors.append(tensor)
                        pending_meta.append(window)
                        pending_keys.append((tid, w_idx))

                        if len(pending_tensors) >= self.batch_size:
                            preds = self._predict_batch(pending_tensors, pending_meta)
                            for (p_tid, p_widx), (lbl, conf) in zip(pending_keys, preds):
                                raw_timelines[p_tid][p_widx]["refined_label"] = lbl
                                raw_timelines[p_tid][p_widx]["confidence"] = conf
                                raw_timelines[p_tid][p_widx]["i3d_refined"] = True
                            pending_tensors.clear()
                            pending_meta.clear()
                            pending_keys.clear()

        if pending_tensors:
            preds = self._predict_batch(pending_tensors, pending_meta)
            for (p_tid, p_widx), (lbl, conf) in zip(pending_keys, preds):
                raw_timelines[p_tid][p_widx]["refined_label"] = lbl
                raw_timelines[p_tid][p_widx]["confidence"] = conf
                raw_timelines[p_tid][p_widx]["i3d_refined"] = True

        tracks_summary: Dict[str, Dict] = {}
        for tid, timeline in sorted(raw_timelines.items()):
            smoothed = self._smooth_timeline(timeline, smooth_k=3)
            counts = Counter(w["refined_label"] for w in smoothed)
            total_w = max(1, len(smoothed))
            tracks_summary[str(tid)] = {
                "track_id": tid,
                "total_frames_logged": len(by_track[tid]),
                "windows_evaluated": len(smoothed),
                "i3d_refined_windows": sum(1 for w in smoothed if w["i3d_refined"]),
                "dominant_activity": counts.most_common(1)[0][0] if counts else "Uncertain / Desk Activity",
                "activity_distribution_pct": {
                    k: round((v / total_w) * 100.0, 1) for k, v in counts.items()
                },
                "timeline": smoothed,
            }

        result = {
            "session_dir": session_dir,
            "backbone": self.backbone_name,
            "clip_len": self.clip_len,
            "batch_size": self.batch_size,
            "tracks": tracks_summary,
        }
        out_path = os.path.join(session_dir, "refined_summary.json")
        with open(out_path, "w", encoding="utf-8") as out_f:
            json.dump(result, out_f, indent=2)
        return result


def main():
    parser = argparse.ArgumentParser(description="Post-session I3D CCTV activity refinement")
    parser.add_argument("--session-dir", required=True, help="Path to session_clips/<session_id> directory")
    parser.add_argument("--clip-len", type=int, default=16, help="Frames per clip window (16-32)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for I3D inference")
    parser.add_argument("--checkpoint", default=None, help="Optional fine-tuned 5-class I3D checkpoint")
    parser.add_argument("--refine-all", action="store_true", help="Run I3D on all windows, not just uncertain/book")
    args = parser.parse_args()

    refiner = PostSessionI3DRefiner(
        clip_len=args.clip_len,
        batch_size=args.batch_size,
        checkpoint_path=args.checkpoint,
    )
    summary = refiner.refine_session(args.session_dir, refine_all=args.refine_all)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
