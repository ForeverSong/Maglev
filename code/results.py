"""File names of the result set that depends on the vehicle-level distributions.

Every result that depends on the vehicle mass model carries the tag of the result set in its file name:
    name("frontier_vehicle_v080")            -> "frontier_vehicle_v080_M075.npz"
    name("frontier_double_loop_v080", "v030") -> "frontier_double_loop_v080_M075_v030.npz"
Results that do not depend on it (stability maps, compliance tables, finite-element and nonlinear checks)
keep their plain names.

TAG = "M075": vehicle mass uniform +-7.53 % (reliability.M_HALF_WIDTH, the current model).
The first result set (M uniform +-13.5 %) has no tag; reproduce or plot it with
    set RESS_RESULT_TAG=        and        set RESS_M_HALF_WIDTH=0.135
"""
import os

TAG = os.environ.get("RESS_RESULT_TAG", "M075")


def name(base, sub=""):
    return base + ("_" + TAG if TAG else "") + ("_" + sub if sub else "") + ".npz"


def path(tmp, base, sub=""):
    return os.path.join(tmp, name(base, sub))


def check_model():
    """Stop if the result-set tag and the vehicle mass model in reliability.py do not belong together."""
    import reliability as rl
    expected = {"M075": rl.PAYLOAD_SHARE / (2.0 - rl.PAYLOAD_SHARE), "": 0.135}
    if TAG in expected and abs(rl.M_HALF_WIDTH - expected[TAG]) > 1e-9:
        raise SystemExit("result set '%s' needs M half width %.5f, but reliability.py uses %.5f "
                         "(set RESS_M_HALF_WIDTH / RESS_RESULT_TAG consistently)" % (TAG, expected[TAG], rl.M_HALF_WIDTH))
