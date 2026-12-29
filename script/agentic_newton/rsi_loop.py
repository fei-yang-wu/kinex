#!/usr/bin/env python3
"""Recursive Self-Improvement (RSI) loop for agentic_newton using gpt-6.3-astra (low).

Stages:
  1. trace:      Bundle failure trace, belief/interrupt history and keyframes into trace_bundle.json.
  2. diagnose:   Multimodal self-diagnosis by gpt-6.3-astra (low) into diagnosis.json.
  3. synthesize: Harness / grounding / guard patch synthesis + verification in script/agentic_newton/.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from hardware import assert_hardware_ready

KINEX = Path(__file__).resolve().parents[2]
EVAL_ROOT = KINEX / "logs" / "agentic_newton_eval"
DEFAULT_TRACE_DIR = EVAL_ROOT / "live-t5"
DEFAULT_OUT = EVAL_ROOT / "rsi_round1"
PY = Path("/home/fwu91/Documents/AgenticRobotics/kinex-sim/.venv/bin/python")


def _find_codex() -> str:
    cand = shutil.which("codex")
    if cand:
        return cand
    local = Path.home() / ".local/bin/codex"
    if local.is_file():
        return str(local)
    raise FileNotFoundError("codex binary not found")


def _strip_fences(text: str) -> str:
    return re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()


def stage_trace(trace_dir: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = sorted((trace_dir / "episodes").rglob("seed*.json"))
    if not candidates:
        raise FileNotFoundError(f"no episode json found under {trace_dir / 'episodes'}")
    ep_path = candidates[0]
    ep = json.loads(ep_path.read_text())
    ex = ep["executive"]

    relative = ep_path.relative_to(trace_dir / "episodes")
    hud = trace_dir / "videos" / relative.with_name(f"{ep_path.stem}_vlm_hud.mp4")
    if not hud.is_file() or hud.is_symlink():
        raise FileNotFoundError(f"missing onboard HUD recording: {hud}")

    btrace = ex.get("belief_trace", [])
    mat_trace = [r for r in btrace if r.get("key") == "target_mat"]
    reset_events = [r for r in btrace if r.get("action") == "reset"]
    low_px_events = [r for r in mat_trace if (r.get("pixels") or 0) <= 400]

    bundle = {
        "episode_id": ep["episode_id"],
        "task": ep["task"],
        "seed": ep["seed"],
        "grounder": ep["grounder"],
        "grounder_meta": ep.get("grounder_meta"),
        "executive_success": ex["executive_success"],
        "message": ex["message"],
        "duration_s": ex["duration_s"],
        "wall_s": ex["wall_s"],
        "grounder_calls": ex["grounder_calls"],
        "slip_arrests": ex["slip_arrests"],
        "fresh_frame_invariant": {
            "checks": ex["fresh_frame_invariant"]["checks"],
            "all_ok": ex["fresh_frame_invariant"]["all_ok"],
        },
        "watcher": ex.get("watcher"),
        "reflex": ex.get("reflex"),
        "actions": ex.get("actions", []),
        "events": ex.get("events", []),
        "interrupts": ex.get("interrupts", []),
        "belief_resets": reset_events,
        "target_mat_trace": mat_trace,
        "target_mat_low_pixel_fixes": low_px_events[:15],
        "target_mat_pixel_stats": {
            "count": len(mat_trace),
            "min_px": min((r["pixels"] for r in mat_trace), default=None),
            "max_px": max((r["pixels"] for r in mat_trace), default=None),
            "median_px": sorted(r["pixels"] for r in mat_trace)[len(mat_trace) // 2] if mat_trace else None,
        },
        "onboard_hud": str(hud.absolute()),
    }
    assert_hardware_ready(bundle, "RSI trace")
    dst = out_dir / "trace_bundle.json"
    dst.write_text(json.dumps(bundle, indent=2))
    print(f"[rsi][stage1] wrote {dst} (task={ep['task']}, hud={hud.name}, actions={len(bundle['actions'])})")
    return dst


def _onboard_frames(bundle, out_dir):
    """Sample only the matching HUD recording, including when resuming diagnosis."""
    assert_hardware_ready(bundle, "RSI diagnosis")
    hud = Path(bundle.get("onboard_hud", ""))
    if ("keyframes" in bundle or hud.name != f"seed{bundle['seed']}_vlm_hud.mp4"
            or not hud.is_file() or hud.is_symlink()):
        raise ValueError("regenerate the trace from the matching onboard HUD recording")
    total = int(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
        "-of", "csv=p=0", str(hud)], text=True).strip())
    frames_dir = Path(tempfile.mkdtemp(prefix="onboard-", dir=out_dir))
    stride = max(1, (total + 7) // 8)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(hud),
                    "-vf", f"select='not(mod(n,{stride}))'", "-fps_mode", "vfr",
                    "-frames:v", "8", str(frames_dir / "hud-%02d.png")], check=True)
    frames = sorted(frames_dir.glob("hud-*.png"))
    if not frames:
        raise ValueError("no frames decoded from onboard HUD")
    return frames


def _snippet(rel_path: str, start: int, end: int) -> str:
    lines = (KINEX / rel_path).read_text().splitlines()
    chunk = [f"{i}: {lines[i - 1]}" for i in range(max(1, start), min(len(lines), end) + 1)]
    return f"=== {rel_path}:{start}-{end} ===\n" + "\n".join(chunk)


def stage_diagnose(out_dir: Path, model: str, effort: str) -> Path:
    bundle_path = out_dir / "trace_bundle.json"
    bundle = json.loads(bundle_path.read_text())
    keyframes = _onboard_frames(bundle, out_dir)
    diag_path = out_dir / "diagnosis.json"
    codex = _find_codex()

    code_ctx = "\n\n".join([
        _snippet("script/agentic_newton/grounding.py", 138, 226),
        _snippet("script/agentic_newton/grounding.py", 317, 331),
        _snippet("script/agentic_newton/habits/executive.py", 164, 233),
        _snippet("script/agentic_newton/habits/executive.py", 309, 345),
        _snippet("script/agentic_newton/habits/executive.py", 543, 612),
    ])
    kf_names = ", ".join(k.name for k in keyframes)
    prompt = (
        "You are performing Recursive Self-Improvement (RSI) failure diagnosis for an agentic robotics harness (Kinex Async).\n"
        f"Inspect the attached onboard camera keyframes ({kf_names}) alongside the "
        "trace bundle and code excerpts below. Focus on generalizable harness/perception/control flaws rather than task-specific hacks.\n\n"
        "Return ONLY valid JSON with keys:\n"
        '  "failure_mode": short snake_case string,\n'
        '  "root_cause": concise technical explanation,\n'
        '  "visual_evidence": array of observations citing specific attached keyframes,\n'
        '  "belief_trace_evidence": array of numbers/events from trace_bundle,\n'
        '  "harness_flaws": array of architectural gaps in grounding.py / habits/executive.py,\n'
        '  "proposed_patch": {"grounding_py": [...], "executive_py": [...], "invariants_to_preserve": [...]},\n'
        '  "test_cases": array of unit test descriptions.\n\n'
        f"TRACE BUNDLE:\n{json.dumps(bundle, indent=1)}\n\nCODE EXCERPTS:\n{code_ctx}\n"
    )
    cmd = [
        codex, "exec",
        "-m", model,
        "-c", f'model_reasoning_effort="{effort}"',
        "--sandbox", "read-only",
        "--ephemeral",
        "--ignore-user-config",
        "--skip-git-repo-check",
    ]
    for kf in keyframes:
        cmd.extend(["-i", str(kf)])
    cmd.extend(["-o", str(diag_path), prompt])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"codex diagnose failed ({proc.returncode}): {proc.stderr[-1000:]}")
    raw = _strip_fences(diag_path.read_text())
    parsed = json.loads(raw)
    diag_path.write_text(json.dumps(parsed, indent=2))
    print(f"[rsi][stage2] wrote {diag_path} (failure_mode={parsed.get('failure_mode')})")
    return diag_path


def stage_synthesize(out_dir: Path, model: str, effort: str) -> Path:
    diag = json.loads((out_dir / "diagnosis.json").read_text())
    guard_path = out_dir / "learned_guard.json"
    synth_msg = out_dir / "synthesize_last_message.txt"
    codex = _find_codex()

    prompt = (
        "You are executing Stage 3 (Skill / Harness Patch Synthesis) of a Recursive Self-Improvement (RSI) loop on Kinex Async.\n"
        "Strict workspace rules:\n"
        "- ONLY edit files under script/agentic_newton/ and write logs/agentic_newton_eval/rsi_round1/learned_guard.json.\n"
        "- NEVER edit packages/core/, packages/*/, or anything outside script/agentic_newton/.\n"
        "- Keep hardware-readiness: NO privileged object poses, NO shear forces.\n"
        "- Do NOT mention 'skydive'. Use Kinex Async terminology.\n\n"
        "Implement the architectural fix diagnosed below:\n"
        "1. In script/agentic_newton/grounding.py:\n"
        "   - Detect border-clipped / truncated 2D detections: either Detection.truncated is True OR any normalized box edge touches the FOV border "
        "(ymin <= 8 or xmin <= 8 or ymax >= 992 or xmax >= 992) or the visible sample count n is critically small (e.g. n < 220 pixels when not an initial coarse far look, or report truncation metadata).\n"
        "   - When fusing a truncated/border-clipped detection into BeliefGraph (via localize or observe / Executive.ground), inflate its positional covariance (e.g. multiply Sigma_world or add radial uncertainty) AND track observation quality metadata (truncated: bool, border_clipped: bool, pixels: int, box).\n"
        "2. In script/agentic_newton/habits/executive.py:\n"
        "   - Track full-view reference quality per BeliefGraph key (e.g. max/recent full-view pixels seen for 'target_mat' or key).\n"
        "   - In _grounding_worker(): ignore 'target_shift' preemption when the triggering detection is truncated/border-clipped OR its pixel count collapsed far below recent full-view observations (e.g., < 25% of recent full-view pixels while < 500 px) — and log a debug/trace event like 'ignored_truncated_shift' or 'low_quality_shift'.\n"
        "   - Also preserve full-view shift sensitivity: if a subsequent unobstructed full-view observation (not border-clipped, healthy pixel count) genuinely shifts > shift_tol_m, still reset BeliefGraph and preempt cleanly!\n"
        "   - Be careful inside Executive.ground(): if a detection is truncated/border-clipped on an ALREADY established belief node (key in self.graph.objects), do NOT hard-reset its BeliefGraph mean blindly on the truncated edge centroid (or gate reset_after_m when truncated so a 77 px corner sliver doesn't overwrite a solid 3000 px belief!).\n"
        "3. In script/agentic_newton/tests/:\n"
        "   - Add deterministic unit tests verifying: (a) truncated / border-clipped detections inflate covariance and neither hijack an established BeliefGraph node nor trigger false 'target_shift' preemption; (b) a genuine full-view shift still triggers 'target_shift' preemption cleanly.\n"
        "4. Write logs/agentic_newton_eval/rsi_round1/learned_guard.json summarizing the synthesized guard parameters, invariants, and modified files.\n"
        "5. Run: /home/fwu91/Documents/AgenticRobotics/kinex-sim/.venv/bin/python -m pytest -q script/agentic_newton/tests\n\n"
        f"DIAGNOSIS JSON:\n{json.dumps(diag, indent=2)}\n"
    )
    cmd = [
        codex, "exec",
        "-m", model,
        "-c", f'model_reasoning_effort="{effort}"',
        "--sandbox", "workspace-write",
        "--ephemeral",
        "--ignore-user-config",
        "-C", str(KINEX),
        "-o", str(synth_msg),
        prompt,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"codex synthesize failed ({proc.returncode}): {proc.stderr[-1000:]}")

    # Verify core diff empty & capture script/agentic_newton diff
    core_diff = subprocess.check_output(["git", "-C", str(KINEX), "diff", "--stat", "packages/core/"], text=True).strip()
    if core_diff:
        raise RuntimeError(f"packages/core/ was modified!\n{core_diff}")
    patch_txt = subprocess.check_output(["git", "-C", str(KINEX), "diff", "script/agentic_newton/"], text=True)
    (out_dir / "agent_patch.diff").write_text(patch_txt)

    # Independent verification
    p_res = subprocess.run([str(PY), "-m", "pytest", "-q", "script/agentic_newton/tests"], cwd=str(KINEX),
                           capture_output=True, text=True)
    n_res = subprocess.run(["setsid", "-w", "node", "--test", "experimental/tests/devices.test.mjs"],
                           cwd=str(KINEX), stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if p_res.returncode != 0 or n_res.returncode != 0:
        raise RuntimeError(f"Post-synthesis tests failed:\nPYTEST:\n{p_res.stdout}\n{p_res.stderr}\nNODE:\n{n_res.stdout}\n{n_res.stderr}")
    print(f"[rsi][stage3] DONE guard_exists={guard_path.is_file()} patch_bytes={len(patch_txt)}")
    print(p_res.stdout.strip().splitlines()[-1])
    print(n_res.stdout.strip().splitlines()[-1])
    return guard_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("trace", "diagnose", "synthesize", "all"), default="all")
    ap.add_argument("--trace-dir", type=Path, default=DEFAULT_TRACE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--effort", default="low")
    args = ap.parse_args()

    if args.stage in ("trace", "all"):
        stage_trace(args.trace_dir, args.out_dir)
    if args.stage in ("diagnose", "all"):
        stage_diagnose(args.out_dir, args.model, args.effort)
    if args.stage in ("synthesize", "all"):
        stage_synthesize(args.out_dir, args.model, args.effort)


if __name__ == "__main__":
    main()
