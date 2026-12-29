"""Use the provisioned Kinex library in exec and its source for standalone evaluation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if "kinex" in sys.modules:
    from kinex.lib import belief
else:
    from experimental.lib import belief

BeliefEdge = belief.BeliefEdge
EntityBelief = belief.EntityBelief
DispatchedGoalSnapshot = belief.DispatchedGoalSnapshot
BeliefGraph, ObjectBelief = belief.BeliefGraph, belief.ObjectBelief
