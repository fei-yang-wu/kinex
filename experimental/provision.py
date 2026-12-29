"""Install experimental devices into a Kinex workspace without touching the runtime or robot profiles."""
import argparse
from datetime import datetime, timezone
from importlib import import_module
import inspect
import json
from pathlib import Path
import shutil

if __package__:
    from .devices.state import services
else:
    from devices.state import services

SOURCE = Path(__file__).resolve().parent
NAMES = ("perception", "belief", "habit", "task_graph", "geometry", "planner", "execution")
SKILLS = {
    "belief-memory": {"belief"}, "habit-hardening": {"habit"}, "task-graph": {"task_graph"},
    "plan-motion": {"belief", "task_graph", "geometry", "planner", "execution"},
}


def profile(name, domain_id, loaded):
    if name not in NAMES:
        raise ValueError(f"unknown device {name}")
    module = import_module(f".devices.{name}", __package__) if __package__ else import_module(f"devices.{name}")
    operations = {}
    for key, fn in services(module.Device).items():
        signature = inspect.signature(fn)
        args = signature.replace(parameters=list(signature.parameters.values())[1:])
        operations[key] = dict(description=f"{key}{args} {inspect.getdoc(fn)}", transport="service",
                               direction="input", type="custom_interfaces/srv/Json",
                               endpoint=f"/kinex/{name}/{key}")
    if hasattr(module.Device, "stop"):
        operations["stop"] = dict(description="Cancel the current reservation.", transport="service",
                                  direction="input", type="std_srvs/srv/Trigger", endpoint=f"/kinex/{name}/stop")
    now = datetime.now(timezone.utc).isoformat()
    return dict(name=name, type="other", description=module.__doc__, loaded=loaded,
                meta=dict(created_at=now, updated_at=now), operations=operations,
                runtime=dict(domain_id=domain_id, nodes=[{"entry": "node.py", "factory": "create"}]))


def provision(workspace, domain_id, loaded=False, names=NAMES):
    if workspace.name != ".kinex" or type(domain_id) is not int or not 0 <= domain_id <= 232:
        raise ValueError("supply a .kinex directory and a ROS domain ID in 0..232")
    profiles = {name: profile(name, domain_id, loaded) for name in names}
    files = {}
    for name in profiles:
        folder = workspace / "devices" / name
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(f"refusing to replace {folder}")
        files[folder / "node.py"] = SOURCE / "devices/node.py"
        files[folder / "implementation/__init__.py"] = SOURCE / "devices" / f"{name}.py"
        parts = ["state"]
        if name in ("geometry", "planner", "execution"):
            parts.append("spatial")
        if name in ("geometry", "perception"):
            parts.append("rgbd")
        for part in parts:
            files[folder / "implementation" / f"{part}.py"] = SOURCE / "devices" / f"{part}.py"
    roots = [SOURCE / "lib" / name for name in profiles]
    roots.extend(SOURCE / "skills" / name for name, deps in SKILLS.items() if deps <= profiles.keys())
    for root in roots:
        for source in root.rglob("*"):
            if source.is_file() and source.suffix in (".py", ".md"):
                files[workspace / source.relative_to(SOURCE)] = source
    for target, source in files.items():
        if target.resolve() != workspace.resolve() / target.relative_to(workspace):
            raise FileExistsError(f"refusing to follow a workspace symlink at {target}")
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise FileExistsError(f"refusing to overwrite {target}")
    for target, source in files.items():
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    for name, data in profiles.items():
        with (workspace / "devices" / name / "profile.yaml").open("x") as file:
            json.dump(data, file, indent=2)
            file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="path to the project's .kinex directory")
    parser.add_argument("--domain-id", required=True, type=int)
    parser.add_argument("--loaded", action="store_true", help="mark devices for startup in this workspace")
    parser.add_argument("--devices", choices=NAMES, nargs="+", default=NAMES)
    args = parser.parse_args()
    provision(args.workspace.resolve(), args.domain_id, args.loaded, args.devices)
