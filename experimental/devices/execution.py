"""Non-actuating prefix dispatch. Require a fresh plan and measured feedback for each segment."""
import math

from .spatial import angle, xyz
from .state import Store, context, number, require, service, text


class Device:
    def __init__(self, workspace):
        self.workspace = workspace
        self.plan = Store(workspace, "planner/plan.json")
        self.active = None
        self.last_revision = self.plan.read()["revision"]
        self.event = "idle"

    def _fresh(self):
        if self.active:
            try:
                current = context(self.workspace)[0]
                require(self.active["context"] == current and self.last_revision == self.plan.read()["revision"],
                        "stale plan")
            except Exception:
                self.active = None
                self.event = "invalidated"
                raise

    @service
    def inspect(self):
        """Get dispatch state. A measured endpoint is independent of task success."""
        self._fresh()
        return dict(event=self.event, active=self.active, last_revision=self.last_revision)

    @service
    def submit(self, plan_revision, expected, observed_start_m, tolerance_m, scope="volume",
               observed_yaw_rad=None, yaw_tolerance_rad=None):
        """Reserve only the first segment of a current plan from its measured start. No robot command."""
        require(self.active is None, "cancel or finish the active segment first")
        plan = self.plan.read()
        require(type(plan_revision) is int and self.last_revision < plan_revision == plan["revision"],
                "stale or already submitted plan")
        require(plan["selected"] is not None, "no feasible path")
        require(scope == plan["scope"], "execution scope does not match plan")
        require(plan["context"] == expected == context(self.workspace)[0], "stale execution context")
        path = plan["points_m"]
        require(len(path) >= 2, "no motion to reserve")
        extra = {}
        if scope == "ground_returns":
            require(abs(angle(angle(observed_yaw_rad) - plan["start_yaw_rad"])) <= number(yaw_tolerance_rad),
                    "start yaw mismatch")
            extra = dict(command=plan["command"], yaw_tolerance_rad=yaw_tolerance_rad)
        require(math.dist(xyz(observed_start_m), path[0]) <= number(tolerance_m), "start mismatch")
        self.active = dict(context=expected, node_id=plan["node_id"], scope=scope, segment_m=path[:2],
                           tolerance_m=tolerance_m, **extra)
        self.last_revision = plan_revision
        self.event = "reserved"
        return self.inspect()

    @service
    def observe(self, plan_revision, measured_end_m, measured_yaw_rad=None):
        """Compare endpoint feedback in scene XYZ with the reserved segment. Replan before another step."""
        self._fresh()
        require(self.active and self.last_revision == plan_revision, "no matching active segment")
        error = math.dist(xyz(measured_end_m), self.active["segment_m"][-1])
        reached = error <= self.active["tolerance_m"]
        extra = {}
        if "command" in self.active:
            yaw_error = abs(angle(angle(measured_yaw_rad) - self.active["command"]["yaw_rad"]))
            reached = reached and yaw_error <= self.active["yaw_tolerance_rad"]
            extra["yaw_error_rad"] = yaw_error
        self.event = "reached" if reached else "deviated"
        self.active = None
        return dict(self.inspect(), error_m=error, **extra)

    @service
    def cancel(self, plan_revision, reason):
        """Cancel this reservation only. Reject late cancellations."""
        require(self.active and self.last_revision == plan_revision, "no matching active segment")
        text(reason)
        self.stop()
        return self.inspect()

    def stop(self):
        self.active = None
        self.event = "cancelled"
