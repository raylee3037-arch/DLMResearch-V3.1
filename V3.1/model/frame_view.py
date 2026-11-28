"""The shared text record. A frame number is a commit boundary, not a denoising step."""
from dataclasses import dataclass
from itertools import groupby
import json


@dataclass(frozen=True)
class FrameEvent:
    frame: int
    source: str
    event_id: str
    text: str
    kind: str = "external"

    def __post_init__(self):
        if type(self.frame) is not int or self.frame < 0 or not isinstance(self.text,str) or not self.text or any(
            not isinstance(v,str) or not v.strip() for v in (self.source,self.event_id,self.kind)
        ):
            raise ValueError("public event needs a commit frame, source, event id, text and provenance")


def canonical_events(events):
    items=tuple(events)
    if any(not isinstance(e,FrameEvent) for e in items):
        raise ValueError("expected public frame events")
    if len({(e.source,e.event_id) for e in items})!=len(items):
        raise ValueError("public event identity must be unique within a trajectory")
    return tuple(sorted(items,key=lambda e:(e.frame,e.source,e.event_id)))


def render_public(channel,events):
    """One batch per commit frame: neither hidden labels/IDs nor recipient-specific timestamps enter KV."""
    rows=[json.dumps({"self_source":channel.owner},ensure_ascii=False,separators=(",",":"))]
    if channel.instruction:rows.append(channel.instruction)
    for frame,group in groupby(canonical_events(events),key=lambda e:e.frame):
        rows.append(json.dumps({"frame":frame,"public":[{"source":e.source,"text":e.text} for e in group]},
                               ensure_ascii=False,separators=(",",":")))
    return "\n".join(rows)


def frame_prompt_ids(codec,channel,events):
    text=render_public(channel,events)
    return codec.prompt_tokens(text) if text.strip() else (*codec.pre,*codec.post)


def frame_prefill(core,codec,channel,events):
    ids=frame_prompt_ids(codec,channel,events)
    prior=channel.prior_embeds
    if prior is None:return core.prefill(ids)
    if len(ids)+prior.shape[-2]>codec.max_prefix:
        raise ValueError("private soft slots and public frame history exceed the codec limit")
    return core.prefill(ids,prior_embeds=prior)
