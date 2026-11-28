"""Free inference on a live input stream. This entry point never opens a supervision file."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from .frame_channels import frame_channels
from .frame_view import FrameEvent
from .patch_clock import PatchClock
from .patch_model import load_patch_candidate


@torch.inference_mode()
def decode_scene(core, codec, scene):
    from .patch_world import PatchWorld
    clock = PatchClock.from_dict(scene["clock"])
    if core.clock != clock:
        raise ValueError("scene physical grid differs from loaded model")
    origin = scene["origin_ms"]
    clock.bounds(0, origin)
    channels = frame_channels(scene["channels"], scene.get("private_seed_text"))
    world = PatchWorld(core, codec, channels, seeds=scene["seeds"], steps=scene.get("solver_budget", 8))
    for row in scene["frames"]:
        if row.get("private_inputs",{}) != {}:
            raise ValueError("this discrete-thought model does not accept per-frame private observations")
        frame = row["frame"]
        world.advance(frame, work=row["work"], thought_work=row.get("thought_work"),
                      external=[FrameEvent(frame=frame, **e) for e in row.get("external", ())])

    def stamped(items):
        return [dict(asdict(item), close_ms=clock.bounds(item.frame, origin)[1]) for item in items]
    return dict(clock=clock.as_dict(), origin_ms=origin, public_tape=stamped(world.transcript),
                generated_increments=stamped(world.public), decisions=stamped(world.outcomes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--scene", type=Path, required=True, help="inference input, not .targets.json")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--adapter", type=Path, help="matching frame-patch adapter; omit for untrained patch parameters")
    p.add_argument("--backbone-id")
    a = p.parse_args()
    scene = json.loads(a.scene.read_text(encoding="utf-8-sig"))
    if scene.get("schema") != "decoder1.frame_patch.scene/1":
        p.error("expected a frame-patch inference scene, not labels or a relative-frame scene")
    clock = PatchClock.from_dict(scene["clock"])
    core, codec, identity = load_patch_candidate(a.model_dir, clock=clock, adapter=a.adapter,
                                                backbone_id=a.backbone_id, device=a.device)
    result = decode_scene(core, codec, scene)
    result["candidate"] = dict(identity,plan=1,role="post_training_mechanism_control")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
