"""Attribute VGGT's camera-pose prediction to every refinement step, not just the last.

VGGT's camera head refines the pose encoding over 4 steps and detaches the running
prediction before feeding it back, so `P_i = detach(P_{i-1}) + D_i`. A loss on the final
pose therefore reaches the backbone through the LAST step's delta only; the other three get
exactly zero gradient. The Fisher trace HeSS defines is the gradient of that loss w.r.t.
the weight, and the truncated value is not that derivative.

`sum_of_deltas_pose` evaluates the same loss on `activate_pose(D_1 + ... + D_4)`. `detach`
changes gradients, not numbers, so this is bit-identical in VALUE to the head's own output
(`check_identity` asserts it), while keeping all four deltas live. Unlike removing the
detach, it adds no cross-iteration path, which VGGT never trained with.

Only `scripts/calibrate_fisher_scores.py` uses this; nothing here mutates the model.
"""

import torch


class DeltaCollector:
    """Collects every `pose_branch` output of one camera-head forward -- one per refinement
    step, and each IS that step's delta. A forward hook rather than a reimplementation of
    `trunk_fn`, so it cannot drift from the vendored original. `final` is the head's own
    last-stage output, the reference `check_identity` compares against."""

    def __init__(self, camera_head):
        self.head = camera_head
        self.deltas = []
        self.final = None
        self._handles = []

    def __enter__(self):
        self.deltas.clear()
        self.final = None
        self._handles = [
            self.head.pose_branch.register_forward_hook(
                lambda _m, _i, out: self.deltas.append(out)),
            self.head.register_forward_hook(
                lambda _m, _i, out: setattr(self, "final", out[-1])),
        ]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False


def sum_of_deltas_pose(camera_head, deltas):
    """`activate_pose(sum of the collected deltas)` -- the final pose encoding with every
    refinement step's delta live in the graph."""
    from vggt.heads.head_act import activate_pose

    if not deltas:
        raise RuntimeError("no pose_branch outputs collected -- was the camera head run "
                           "inside the collector's context?")
    total = deltas[0]
    for d in deltas[1:]:
        total = total + d
    return activate_pose(total, trans_act=camera_head.trans_act,
                         quat_act=camera_head.quat_act, fl_act=camera_head.fl_act)


def check_identity(camera_head, deltas, reference, atol=1e-5):
    """`sum_of_deltas_pose`, asserted equal to `reference` (the head's own last output). If
    the refinement ever stops being a plain delta sum, the surrogate is no longer the same
    prediction and every table built on it would be quietly wrong."""
    got = sum_of_deltas_pose(camera_head, deltas)
    if not torch.allclose(got.float(), reference.float(), atol=atol):
        raise RuntimeError(
            "sum-of-deltas does not reproduce the camera head's own output "
            f"(max |diff| {(got.float() - reference.float()).abs().max().item():.3e})")
    return got
