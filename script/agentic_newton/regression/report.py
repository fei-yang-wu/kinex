"""Offline case-by-case audit of the matched recording and the three simulation cohorts."""
import argparse
import json
import math
import os
from html import escape
from pathlib import Path

from audit import approaches, require
from campaign import MANIFEST, decode, read


def native(folder, case, verified):
    verdict = read(folder / "verdict.json")
    meta = verdict["meta"]
    require(meta == read(folder / (meta["name"] + "_meta.json")), "inconsistent native records")
    require(read(folder / "request.json")["spec"] == case, "wrong manifest case")
    require((meta["task"], meta["seed"]) == (case["task"], case["seed"]), "wrong native trial")
    judge = meta["measures"]
    checks, observed = approaches(folder, verdict["episode"])
    matched = not case.get("clip") or case["clip"] == judge.get("clip")
    require(matched == verdict["matched"] and meta["passed"] == judge["passed"], "native judge mismatch")
    falls = judge["falls"] if meta["robot"] == "g1" else None
    stops, matches, refused = [], [], []
    events = folder / "devices.jsonl"
    if events.exists():
        for line in events.read_text().splitlines():
            event = json.loads(line)
            if event["request"]["stage"] == "reserve":
                matches.append(event["result"]["matched"])
            if not event["result"]["allowed"]:
                stops.append(event["request"]["stage"])
                refused.append(event["result"])
    require(not any(matches), "unexpected matching habit in a fresh native workspace")
    device = observed and verdict["check"]
    passed = matched and judge["passed"] and device and not falls and not judge.get("fell")
    require(passed == verdict["passed"], "native outcome mismatch")
    require(int(verified["clean"]["nb_read_frames"]) == meta["frames"] ==
            int(verified["pip"]["nb_read_frames"]), "truncated recording")
    reasons = []
    for name, obj in judge.get("objects", {}).items():
        if not obj["lifted"]:
            reasons.append(f"{name} was never lifted")
        if not obj["on_mat"]:
            reasons.append(f"{name} off mat ({obj['target_error_m']:.3f} m from centre)")
        if obj["upright_cos"] <= .95:
            reasons.append(f"{name} not upright")
        if not obj["released"]:
            reasons.append(f"{name} still in robot contact")
        if obj["drift_1s_m"] >= .01:
            reasons.append(f"{name} moved {obj['drift_1s_m']:.3f} m over final second")
    if not judge.get("objects") and "lifted" in judge and not judge["lifted"]:
        reasons.append("no lift")
    if stops:
        for stage, refusal in zip(stops, refused):
            if stage == "reserve":
                reasons.append(f"approach refused (start error {refusal['start_error_m']*1000:.1f} mm)")
            else:
                reasons.append(f"endpoint deviation {refusal['feedback']['error_m']*1000:.1f} mm")
    elif not observed:
        reasons.append("no completed approach check")
    if not matched:
        reasons.append("clip differs from reference")
    if falls:
        reasons.append("robot fell")
    if not judge["passed"] and not reasons:
        reasons.append("native task judge failed")
    return dict(judge=judge["passed"], device=device, matched=matched, passed=passed, falls=falls,
                findings=reasons, objects=judge.get("objects"), refusals=refused,
                object_fell=judge.get("fell"), steps=meta["steps"], sim_s=meta["sim_time_s"],
                error_m=judge.get("target_error_m"), checks=checks, stopped=stops, run=verdict["episode"],
                kind=judge["kind"], attempts=judge["metrics"].get("attempts", []),
                habit_execution="none", habit_matches=matches, habit_used=None,
                video=folder / (meta["name"] + "_clean.mp4"), record=folder / "verdict.json",
                stream=verified["clean"])


def halo(folder, case, verified):
    summary = folder.parents[1] / "summary.json"
    ep, = [e for e in read(summary)["episodes"] if e["id"] == case["case"]]
    require((ep["task"], ep["seed"], ep["role"], ep["run_id"]) ==
            (case["task"], case["seed"], case["role"], verified["run"]), "wrong HALO episode")
    checks, stops = [], []
    usage = ep.get("habit_status_used", "none")
    require(usage == expected_habit(case), "unexpected HALO habit use")
    require(bool(ep.get("habit_used")) == (usage != "none"), "missing habit identity")
    for stage in ep["posture"]:
        start, end = stage["before"], stage["after"]
        plan, segment = start["plan"], start["segment"]["active"]
        require(plan["context"] == segment["context"] and plan["context"]["episode_id"] == ep["id"]
                and plan["context"]["scene_revision"] == start["scene"]["revision"]
                and segment["node_id"] == stage["node"] == plan["node_id"]
                and segment["scope"] == plan["scope"] == "support_clearance"
                and plan["selected"] == "stance" and plan["points_m"] == segment["segment_m"]
                and plan["revision"] == end["feedback"]["last_revision"], "HALO stale dispatch")
        error = math.dist(end["measured"], segment["segment_m"][1])
        require(math.isclose(error, end["feedback"]["error_m"]), "HALO FK error mismatch")
        checks.append(dict(node=stage["node"], end_error_m=error, height_m=end["measured"][2],
                           reached=end["allowed"] and end["feedback"]["event"] == "reached"))
        if not end["allowed"]:
            stops.append(stage["node"])
    device = bool(checks and verified["evidence"] and verified["habit"] and all(c["reached"] for c in checks))
    require(bool(device and ep["passed"] and ep["judge_passed"] and not ep["falls"] and
                 verified["recovery"]) == verified["passed"], "HALO verdict mismatch")
    return dict(judge=ep["judge_passed"], device=device, matched=True, passed=verified["passed"],
                findings=["object dropped"] if ep.get("dropped") else [],
                falls=ep["falls"], dropped=ep.get("dropped"), steps=ep["steps"], sim_s=ep["sim_t_s"],
                error_m=ep.get("target_error_m"), checks=checks, stopped=stops, run=ep["run_id"],
                habit=ep["habit_status_after"], habit_used=ep["habit_used"], habit_execution=usage,
                door_habit=bool(ep.get("door_guard")), rtf=ep["rtf"],
                recovery=verified["recovery"], contact=ep.get("contact_confirmed"),
                video=folder / "raw_video/third_person.mp4", record=folder / "verified.json",
                stream=verified["video"])


def expected_habit(case):
    role = case.get("role", "source")
    if role == "source":
        return "none"
    return "candidate" if role == "held_out_promote" else "active"


def collect(root, verify):
    rows = []
    for i, case in enumerate(MANIFEST, 1):
        stack = case["task"].split("/")[0]
        folder = root / case["suite"] / case["case"] if stack == "halo" else root / stack / f"{i:02}"
        row = dict(id=i, stack=stack, reference=case, expected_habit=expected_habit(case),
                   policy="HALO showcase" if stack == "halo" else "native controller",
                   in_motion_model_replan=False)
        rows.append(row)
        if not (folder / "verified.json").exists():
            continue
        entry = read(folder / "verified.json")
        if stack == "halo":
            require(entry["id"] == i, "wrong HALO case number")
        result = (halo if stack == "halo" else native)(folder, case, entry)
        video = result["video"]
        require(video.is_file() and video.stat().st_size > 0, f"missing spectator video {video}")
        if verify:
            require(decode(video) == result["stream"], f"changed video {video}")
        for key in ("video", "record"):
            result[key] = str(result[key].relative_to(root))
        row.update(result)
    complete = [r for r in rows if "passed" in r]
    require(len({r["run"] for r in complete}) == len(complete), "duplicate run")
    require(len({r["video"] for r in complete}) == len(complete), "duplicate video")
    return rows


def counts(rows):
    complete = [r for r in rows if "passed" in r]
    return dict(total=len(rows), verified=len(complete), judge=sum(r["judge"] for r in complete),
                device=sum(r["device"] for r in complete), passed=sum(r["passed"] for r in complete),
                falls=sum(r["falls"] or 0 for r in complete), stops=sum(bool(r["stopped"]) for r in complete),
                vega_object_falls=sum(bool(r.get("object_fell")) for r in complete),
                halo_drops=sum(bool(r.get("dropped")) for r in complete),
                failed_ids=[r["id"] for r in complete if not r["passed"]])


def report(root, verify=False):
    rows = collect(root, verify)
    stats = {k: counts([r for r in rows if r["stack"] == k]) for k in ("g1_newton", "vega_wuji", "halo")}
    stats["all"] = counts(rows)
    interruptions = []
    for marker in sorted(root.glob("halo_*/interrupted/*/interruption.json")):
        record = read(marker)
        video = marker.parent / record["video"]
        record["video"] = str(video.relative_to(root))
        record["stream"] = decode(video)
        interruptions.append(record)
    comparison = read(root / "comparison.json")
    by_habit = {k: counts([r for r in rows if r["expected_habit"] == k])
                for k in ("none", "candidate", "active")}
    pilots = {d: read(root / d / "audit.json") for d in ("fresh", "fresh-retry")
              if (root / d / "audit.json").is_file()}
    result = {"comparison": comparison, "counts": stats, "habit_groups": by_habit, "separate_pilot": pilots,
              "cases": rows, "interruptions": interruptions}
    (root / "results.json").write_text(json.dumps(result, indent=2))
    out = ['''<!doctype html><meta charset="utf-8"><title>Kinex simulation regression</title>
    <style>body{font:16px system-ui;margin:3% auto;width:94%;max-width:1250px;color:#16324a}
    table{border-collapse:collapse;width:100%;text-align:left}td,th{padding:7px;border-bottom:1px solid #cedae3}
    th{background:#ecf2f9;position:sticky;top:0}.fail{background:#ffeddb}a{color:#005caf}
    video{width:100%;max-height:46vh;background:#132332}button,select{padding:6px}p{line-height:1.5}</style>
    <h1>Kinex simulation baselines</h1>
    <p>These historical policies run checks at motion boundaries. None of these 57 episodes tests
    a model replanning during motion. A new habit registered after measurement does not count as
    execution. Source trials can write candidate habits. Only later trials can run them.</p>
    <p>Each row represents a previous win. The judge scores the task. The device column checks reservations
    and measured feedback on the G1 grasp slide, Vega palm approach or HALO stance transitions.
    HALO also requires the expected habit state. The combined result includes clip identity and the
    intentional re-aim on case 43. Historical HALO scene and localization inputs are simulation-only.</p>''']
    out.append("<p>" + " &nbsp; · &nbsp; ".join(
        f'<b>{k}</b> {c["passed"]}/{c["total"]} retained ({c["verified"]} verified)'
        for k, c in stats.items()) + "</p>")
    out.append("<p>Habit execution · " + " · ".join(
        f'<b>{k}</b> {c["passed"]} passed, {c["verified"]} verified of {c["total"]}'
        for k, c in by_habit.items()) + "</p>")
    if pilots:
        out.append('<h2>Separate fresh-agent pilot</h2>')
    for folder, pilot in pilots.items():
        status = "Interrupted" if pilot["errors"] else ("Task passed" if pilot["judge"] else "Task failed")
        motion = "Replanned during motion" if pilot["agent_replanned_in_motion"] else "No in-motion update"
        out.append(f'<p><a href="{folder}/fresh_clean.mp4">{folder}</a> · {status} · {motion}'
                   f' · <a href="{folder}/audit.json">Decision trace and timing</a></p>')
        if pilot["in_motion_windows"]:
            window, timing = pilot["in_motion_windows"][0], pilot["model_latency"]
            out.append(f'<p>At tick {window["first_detection_tick"]}, the first changed pad estimate left '
                       f'{window["wall_ms_left"]/1000:.3f} wall seconds in that walk. Calls took '
                       f'{timing["min_ms"]/1000:.3f}–{timing["max_ms"]/1000:.3f} seconds. '
                       'The detector required two readings within 55 mm and never requested a plan during the walk.</p>')
    out.append('<h2>Historical cases</h2>')
    out.append("<ul>")
    for row in rows:
        if row.get("passed") is False:
            detail = ", ".join(row["findings"]) or "review stage evidence"
            out.append(f'<li><a href="{escape(row["video"])}">Case {row["id"]}</a> · '
                       f'{escape(row["reference"]["task"])} · {escape(detail)}</li>')
    out.append("</ul>")
    for stop in interruptions:
        out.append(f'<p>Interrupted before motion · <a href="{escape(stop["video"])}">{escape(stop["case"])}</a>'
                   f' · {escape(stop["reason"])}. The retry is scored separately below.</p>')
    out.append("<p>G1 matched pair")
    for key, title in (("controller", "Controller"), ("devices", "Devices")):
        trial = comparison[key]
        path = os.path.relpath(Path(trial["path"]) / "g1_pick_place_local_clean.mp4", root)
        out.append(f' · <a href="{escape(path)}">{title}</a> {trial["time_s"]:.2f} s, '
                   f'{1000 * trial["error_m"]:.1f} mm')
    out.append(''' &nbsp;
    <a href="comparison.json">Metrics</a> &nbsp; <a href="results.json">All evidence</a></p>
    <video id="player" controls playsinline preload="none"></video><p id="caption">Select a third-person video below.</p>
    <select id="filter"><option value="">All cases</option><option value="fail">Regressions</option>
    <option value="pending">Pending</option><option value="none">No habit executed</option>
    <option value="candidate">Candidate habit</option><option value="active">Active habit</option>
    <option>g1_newton</option><option>vega_wuji</option><option>halo</option></select>
    <table><thead><tr><th>#<th>Task<th>Seed<th>Suite / role<th>Habit run<th>Judge<th>Devices<th>Combined<th>Sim s<th>Review</tr></thead><tbody>''')
    def verdict(flag):
        return "Pass" if flag else "Fail"
    for r in rows:
        c = r["reference"]
        state = "pending" if "passed" not in r else ("ok" if r["passed"] else "fail")
        cells = [r["id"], c["task"], c["seed"], c["suite"] + " " + c.get("role", ""),
                 r.get("habit_execution", "—")]
        tail = ""
        if state == "pending":
            cells += ["—", "—", "Pending", "—"]
        else:
            cells += [verdict(r[k]) for k in ("judge", "device", "passed")] + [round(r["sim_s"], 2)]
            tail = f'<a class="play" href="{escape(r["video"])}">Video</a> · <a href="{escape(r["record"])}">Data</a>'
        out.append(f'<tr class="{state} {r["stack"]} {r["expected_habit"]}">' + "".join(f"<td>{escape(str(v))}</td>" for v in cells)
                   + "<td>" + tail + "</td></tr>")
    out.append('''</tbody></table><script>
    const player=document.querySelector("video")
    document.querySelectorAll(".play").forEach(a=>a.onclick=e=>{
      e.preventDefault()
      player.src=a.href
      document.querySelector("#caption").textContent=Array.from(a.closest("tr").cells).slice(0,4).map(c=>c.textContent).join(" · ")
      player.scrollIntoView({block:"center"})
      player.play()
    })
    document.querySelector("#filter").onchange=e=>document.querySelectorAll("tbody tr").forEach(
      r=>r.hidden=!!e.target.value && !r.classList.contains(e.target.value))
    </script>''')
    (root / "index.html").write_text("\n".join(out))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true", help="decode every third-person video again")
    args = parser.parse_args()
    report(args.root.resolve(), args.verify)
