"""Review sensor acquisitions in order. All overlays use only onboard returns and device replies."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def export(root):
    onboard = root / ".kinex/onboard"
    protocol = json.loads((root / "protocol.json").read_text())
    frames = []
    for line in (root / "decisions.jsonl").read_text().splitlines():
        call = json.loads(line)
        assert call["episode"] == protocol["episode"]
        q, r = call["request"], call["result"]
        if q["stage"] not in ("visual", "support"):
            continue
        key = q["capture"]
        assert key.isdecimal()
        masks = sorted(onboard.glob(key + "-mask-*.png"))
        sample = r.get("sample", {})
        if q["stage"] == "support":
            status = "supported" if r.get("verified") else "unverified"
        else:
            status = sample.get("status") or ("mask" if masks else "miss")
        entry = dict(tick=q["tick"], capture=key, capture_s=q["capture_s"], query=q.get("prompt"),
                     masks=len(masks), entity=q.get("entity", "support"), status=status,
                     measurement=sample, track=r.get("estimate"), support=r if q["stage"]=="support" else None)
        frames.append(entry)
    if not frames:
        raise ValueError("no recorded onboard frames")
    (root / "seed0.json").write_text(json.dumps(dict(episode=protocol["episode"], frames=frames), indent=2))
    target = root / "seed0_vlm_hud.mp4"
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 21)
    bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 23)
    command = ["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","960x720",
               "-r","25","-i","-","-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(target)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for row in frames:
            key = row["capture"]
            picture = Image.open(onboard / (key+".png")).convert("RGB")
            for path in sorted(onboard.glob(key+"-mask-*.png")):
                mask = Image.open(path).convert("L")
                picture.paste((253,181,52), mask=mask.point(lambda x: x//3))
                ImageDraw.Draw(picture).rectangle(mask.getbbox(), outline=(255,196,66), width=2)
            if row["status"] == "observed":
                with np.load(onboard / (key+".npz")) as data:
                    assert int(data["tick"]) == row["tick"]
                    fx,fy,cx,cy = data["intrinsics"]
                    p = np.linalg.solve(data["world_from_camera"], [*row["measurement"]["centre"],1])
                    if p[2] < 0:
                        x,y = cx - fx*p[0]/p[2] - .5, cy + fy*p[1]/p[2] - .5
                        ImageDraw.Draw(picture).ellipse((x-6,y-6,x+6,y+6),outline="white",width=2)
            picture.thumbnail((960,562))
            scale = min(960/picture.width,562/picture.height)
            picture = picture.resize((round(picture.width*scale),round(picture.height*scale)))
            out = Image.new("RGB",(960,720),"#0f1a26")
            out.paste(picture, ((960-picture.width)//2,64+(562-picture.height)//2))
            draw = ImageDraw.Draw(out)
            draw.text((22,16),"G1    /    ONBOARD RGB-D    •    Samples",font=bold,fill="white")
            draw.text((938,16),f"Tick {row['tick']}   ·   {row['capture_s']:.2f} s",anchor="ra",font=font,fill="#b8ccd5")
            label = "SAM 3   ·   "+row["query"] if row["query"] else "Geometry" if row["support"] else "RGB-D tracking"
            draw.text((22,638),label,font=bold,fill="#ffcd72" if row["query"] else "#8de8cd")
            draw.text((938,638),row["entity"]+"   /   "+row["status"],font=bold,anchor="ra",fill="white")
            draw.text((22,677),"Variable sample intervals    •    Gold masks    •    White tracked center",font=font,fill="#b8ccd5")
            proc.stdin.write(out.tobytes() * (21 if row["query"] or row["support"] else 5))
        proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")
    print(target, len(frames))


if __name__ == "__main__":
    export(Path(sys.argv[1]))
