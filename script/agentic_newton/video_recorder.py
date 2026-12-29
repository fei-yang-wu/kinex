"""Zero-overhead live .mp4 recorder for agentic_newton episodes.

Writes two streams concurrently via /usr/bin/ffmpeg while an episode executes:
  - <stem>_onboard.mp4 : clean onboard camera_head RGB frames scaled to (960, 600)
  - <stem>_vlm_hud.mp4 : onboard stream overlaid with latest VLM bbox, belief summary,
                         and live generation/tactile/phase HUD
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont

    _HAS_PIL = True
except ImportError:  # pragma: no cover - fallback for slim non-ROS test envs
    _HAS_PIL = False

OUT_W, OUT_H = 960, 600


def _load_fonts():
    if not _HAS_PIL:
        return None
    bold = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    reg = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    mono = Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
    if bold.is_file() and reg.is_file() and mono.is_file():
        return (
            ImageFont.truetype(str(bold), 15),
            ImageFont.truetype(str(reg), 14),
            ImageFont.truetype(str(mono), 13),
        )
    d = ImageFont.load_default()
    return d, d, d


def _resize_rgb(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w_out, h_out = size
    if rgb.shape[1] == w_out and rgb.shape[0] == h_out:
        return np.ascontiguousarray(rgb, np.uint8)
    if _HAS_PIL:
        img = Image.fromarray(np.ascontiguousarray(rgb, np.uint8)).resize((w_out, h_out), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)
    yi = np.linspace(0, rgb.shape[0] - 1, h_out).astype(int)
    xi = np.linspace(0, rgb.shape[1] - 1, w_out).astype(int)
    return np.ascontiguousarray(rgb[yi[:, None], xi[None, :]], np.uint8)


def _draw_box_numpy(arr: np.ndarray, box_norm, color: tuple[int, int, int]) -> np.ndarray:
    h, w, _ = arr.shape
    ymin, xmin, ymax, xmax = box_norm
    x0 = int(np.clip(xmin / 1000.0 * w, 0, w - 1))
    x1 = int(np.clip(xmax / 1000.0 * w, 0, w - 1))
    y0 = int(np.clip(ymin / 1000.0 * h, 0, h - 1))
    y1 = int(np.clip(ymax / 1000.0 * h, 0, h - 1))
    t = 3
    arr[max(0, y0 - t) : min(h, y0 + t), x0 : x1 + 1] = color
    arr[max(0, y1 - t) : min(h, y1 + t), x0 : x1 + 1] = color
    arr[y0 : y1 + 1, max(0, x0 - t) : min(w, x0 + t)] = color
    arr[y0 : y1 + 1, max(0, x1 - t) : min(w, x1 + t)] = color
    return arr


class LiveEpisodeVideoRecorder:
    """Encodes onboard RGB + live VLM/Belief HUD streams via ffmpeg."""

    def __init__(
        self,
        out_dir,
        stem: str,
        *,
        fps: int = 15,
        scale_size: tuple[int, int] = (OUT_W, OUT_H),
        title: str = "Kinex Async",
    ):
        self.out_dir = Path(out_dir)
        self.stem = stem
        self.fps = int(fps)
        self.scale_size = (int(scale_size[0]), int(scale_size[1]))
        self.title = title
        self.onboard_mp4 = self.out_dir / f"{stem}_onboard.mp4"
        self.vlm_hud_mp4 = self.out_dir / f"{stem}_vlm_hud.mp4"
        self._fonts = _load_fonts()
        self._proc_onboard = None
        self._proc_hud = None
        self.frames = 0
        self._last_onboard = None
        self._last_hud = None
        self._closed = False

    def _spawn(self, dst: Path) -> subprocess.Popen:
        dst.parent.mkdir(parents=True, exist_ok=True)
        w, h = self.scale_size
        cmd = [
            "/usr/bin/ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dst),
        ]
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def _render_hud(self, clean_rgb: np.ndarray, hud: dict) -> np.ndarray:
        if not _HAS_PIL:
            out = clean_rgb.copy()
            vis = hud.get("vlm_vis")
            if vis and vis.get("box"):
                c = (52, 211, 153) if vis.get("accepted", True) else (251, 191, 36)
                _draw_box_numpy(out, vis["box"], c)
            return out

        w, h = self.scale_size
        canvas = Image.fromarray(clean_rgb).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        font_bold, font_reg, font_mono = self._fonts

        # Top telemetry bar
        t_s = float(hud.get("stamp_s", 0.0))
        gen = int(hud.get("generation", 0))
        phase = str(hud.get("phase") or "idle")
        peak_n = float(hud.get("peak_n", 0.0))
        vlm_lbl = str(hud.get("grounder_label") or "VLM")
        top1 = f"{self.title}  |  {vlm_lbl}"
        top2 = f"t={t_s:6.1f}s   gen={gen}   phase={phase}   tactile={peak_n:5.1f} N"
        b1 = draw.textbbox((0, 0), top1, font=font_bold)
        b2 = draw.textbbox((0, 0), top2, font=font_reg)
        top_w = min(w - 24, max(b1[2] - b1[0], b2[2] - b2[0]) + 24)
        draw.rounded_rectangle([12, 12, 12 + top_w, 60], radius=8, fill=(14, 17, 22, 195), outline=(220, 225, 232, 110))
        draw.text((22, 17), top1, font=font_bold, fill=(244, 246, 250, 250))
        draw.text((22, 37), top2, font=font_reg, fill=(195, 212, 232, 245))

        # Latest VLM bounding box (green = accepted belief, amber = rejected truncated/low quality)
        vis = hud.get("vlm_vis")
        if vis and vis.get("box") is not None and (t_s - float(vis.get("stamp_s", t_s))) <= 12.0:
            ymin, xmin, ymax, xmax = vis["box"]
            x0 = int(np.clip(xmin / 1000.0 * w, 0, w - 1))
            x1 = int(np.clip(xmax / 1000.0 * w, 0, w - 1))
            y0 = int(np.clip(ymin / 1000.0 * h, 0, h - 1))
            y1 = int(np.clip(ymax / 1000.0 * h, 0, h - 1))
            accepted = bool(vis.get("accepted", True))
            col = (52, 211, 153, 245) if accepted else (251, 191, 36, 245)
            fill_tag = (16, 65, 48, 220) if accepted else (82, 54, 10, 220)
            draw.rectangle([x0, y0, x1, y1], outline=col, width=3)
            status = "OK" if accepted else f"REJECT:{vis.get('reason', 'clip')}"
            tag = f"{vis.get('label', vis.get('key', ''))} ({vis.get('pixels', 0)} px) [{status}]"
            tb = draw.textbbox((0, 0), tag, font=font_mono)
            tw, th = tb[2] - tb[0] + 12, tb[3] - tb[1] + 8
            tx = max(8, min(x0, w - tw - 8))
            ty = max(66, y0 - th - 4) if y0 - th - 4 >= 66 else min(h - th - 66, y1 + 4)
            draw.rounded_rectangle([tx, ty, tx + tw, ty + th], radius=5, fill=fill_tag, outline=col, width=1)
            draw.text((tx + 6, ty + 3), tag, font=font_mono, fill=(248, 250, 252, 250))

        # Bottom BeliefGraph + counter pill
        beliefs = hud.get("beliefs") or {}
        b_parts = [f"{k}: [{m[0]:.2f},{m[1]:.2f},{m[2]:.2f}]" for k, m in list(beliefs.items())[:2]]
        b_text = " | ".join(b_parts) if b_parts else "beliefs: empty"
        cnt_text = (
            f"calls={int(hud.get('calls', 0))}  "
            f"preempts={int(hud.get('interrupts', 0))}  "
            f"guard_reject={int(hud.get('rejected', 0))}"
        )
        bb1 = draw.textbbox((0, 0), b_text, font=font_mono)
        bb2 = draw.textbbox((0, 0), cnt_text, font=font_mono)
        bot_w = min(w - 24, max(bb1[2] - bb1[0], bb2[2] - bb2[0]) + 24)
        by = h - 58
        draw.rounded_rectangle([12, by, 12 + bot_w, h - 12], radius=8, fill=(14, 17, 22, 195), outline=(220, 225, 232, 110))
        draw.text((22, by + 6), b_text, font=font_mono, fill=(182, 232, 210, 245))
        draw.text((22, by + 24), cnt_text, font=font_mono, fill=(215, 222, 232, 245))

        return np.asarray(Image.alpha_composite(canvas, overlay).convert("RGB"), dtype=np.uint8)

    def record(self, frame, hud_state: dict | None = None) -> None:
        if self._closed:
            return
        if self._proc_onboard is None:
            self._proc_onboard = self._spawn(self.onboard_mp4)
            self._proc_hud = self._spawn(self.vlm_hud_mp4)
        clean_rgb = _resize_rgb(frame.rgb, self.scale_size)
        hud_rgb = self._render_hud(clean_rgb, hud_state or {"stamp_s": getattr(frame, "stamp_s", 0.0)})
        cb, hb = clean_rgb.tobytes(), hud_rgb.tobytes()
        self._proc_onboard.stdin.write(cb)
        self._proc_hud.stdin.write(hb)
        self._last_onboard = cb
        self._last_hud = hb
        self.frames += 1

    def close(self) -> dict | None:
        if self._closed:
            return None
        self._closed = True
        if self._proc_onboard is None:
            return None
        try:
            if self._last_onboard is not None and self._last_hud is not None:
                for _ in range(self.fps):
                    self._proc_onboard.stdin.write(self._last_onboard)
                    self._proc_hud.stdin.write(self._last_hud)
                    self.frames += 1
        finally:
            for p in (self._proc_onboard, self._proc_hud):
                if p and p.stdin:
                    p.stdin.close()
        rc_o = self._proc_onboard.wait()
        rc_h = self._proc_hud.wait()
        if rc_o != 0 or rc_h != 0:
            raise RuntimeError(f"LiveEpisodeVideoRecorder ffmpeg failed: onboard={rc_o}, hud={rc_h}")
        return {
            "onboard_mp4": str(self.onboard_mp4),
            "vlm_hud_mp4": str(self.vlm_hud_mp4),
            "frames": int(self.frames),
            "fps": int(self.fps),
            "video_s": round(self.frames / self.fps, 2),
        }
