"""Provision the bundled Kinex SAM 3 model once and attach it to fresh local workspaces."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import urllib.error
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT.parent / "kinex-sim"
BUNDLE = ROOT / "packages/core/assets/builtin/device/sam3"
PROJECT = Path(os.environ.get("KINEX_PYTHON_PROJECT", SIM / ".workspaces/halo-door/.kinex/python"))
# Hugging Face LFS digest for the revision in Kinex's device guide.
SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kinex/sam3" / SHA256[:12]


def profile(domain):
    data = yaml.safe_load((BUNDLE / "DEVICE.md").read_text().split("```yaml\n")[1].split("```")[0])
    now = datetime.now(timezone.utc).isoformat()
    data.update(variant="sam3", compute=dict(kind="cuda", index=0), loaded=True,
                meta=dict(created_at=now, updated_at=now))
    data["runtime"]["domain_id"] = domain
    return data


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def access():
    source = profile(0)["artifacts"][0]["source"]
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    path = Path(os.environ.get("HF_TOKEN_PATH", home / "token"))
    token = os.getenv("HF_TOKEN") or (path.read_text().strip() if path.is_file() else "")
    if not token:
        raise SystemExit("No Hugging Face login. Use hf auth login on the approved account.")
    url = "https://huggingface.co/{repo}/resolve/{revision}/{filename}".format(**source)
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token}, method="HEAD")
    # Never follow redirects with the user's credential or log signed URLs.
    try:
        with urllib.request.build_opener(NoRedirect).open(req, timeout=15) as response:
            code = response.status
    except urllib.error.HTTPError as exc:
        code = exc.code
        if code == 403 and "awaiting" in exc.headers.get("X-Error-Message", "").lower():
            raise SystemExit("facebook/sam3 access is awaiting review. Keep the existing login.") from None
    if code not in (200, 302, 307):
        raise SystemExit(f"facebook/sam3 checkpoint returned HTTP {code}. Check access and token scope.")
    print("Hugging Face permits the pinned facebook/sam3 checkpoint request.")


def verify():
    path = CACHE / "weights/sam3.pt"
    if not path.is_file():
        raise SystemExit("Run python3 experimental/sam3_device.py prepare before starting a SAM 3 episode.")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise SystemExit("SAM 3 checkpoint differs from the pinned LFS digest.")


def prepare():
    if not (CACHE / "weights/sam3.pt").exists():
        access()
        source = profile(0)["artifacts"][0]["source"]
        # Let the Hub client use its normal login. Keep credentials out of the Kinex workspace.
        hf = shutil.which("hf") or ROOT.parents[1] / "SL/ImitationLab/.pixi/envs/isaaclab/bin/hf"
        try:
            subprocess.run([hf, "download", source["repo"], source["filename"], "--revision", source["revision"],
                            "--local-dir", CACHE / "weights"], check=True)
        except subprocess.CalledProcessError:
            # Some hf/Click combinations raise Exit(0) after writing the complete artifact.
            # Proceed only if the file exists and passes the pinned digest check below.
            if not (CACHE / "weights/sam3.pt").is_file():
                raise
    verify()
    env = dict(os.environ)
    env.pop("HF_TOKEN", None)
    env["PATH"] = str(SIM / ".runtime/tools/bin") + os.pathsep + env["PATH"]
    subprocess.run(["bash", BUNDLE / "setup.sh", "--dir", CACHE, "--python",
                    PROJECT / ".pixi/envs/default/bin/python", "--compute", "cuda:0"], env=env, check=True)


def attach(workspace, domain):
    verify()
    if workspace.name != ".kinex" or not 0 <= domain <= 232:
        raise ValueError("expected a .kinex workspace and valid domain")
    folder = workspace / "devices/sam3"
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("sam3", "weights", "site"):
        (folder / name).symlink_to((CACHE / name).resolve(strict=True), target_is_directory=True)
    for name in ("env.sh", "node.py"):
        shutil.copy2(BUNDLE / name, folder / name)
    (folder / "profile.yaml").write_text(json.dumps(profile(domain), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "prepare", "attach"])
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--domain-id", type=int, default=93)
    args = parser.parse_args()
    if args.action == "check":
        access()
    elif args.action == "prepare":
        prepare()
    elif args.workspace is not None:
        attach(args.workspace, args.domain_id)
    else:
        parser.error("attach needs --workspace")
