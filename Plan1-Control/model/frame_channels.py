"""Owner-local roles, initial conditions and public task instructions."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True, eq=False)
class LocalChannel:
    """Explicit active local generator. Priors never go into broadcast or routed payloads."""
    owner: str
    task: str = ""
    role_text: str = ""
    prior_embeds: torch.Tensor | None = None
    output_instruction: str = ""  # owner-visible audience/format, never a hidden reference answer

    def __post_init__(self):
        if not isinstance(self.owner,str) or not self.owner.strip():
            raise ValueError("owner ID required")
        if not all(isinstance(x,str) for x in (self.task,self.role_text,self.output_instruction)):
            raise ValueError("private task, role and output instruction must be text if provided")
        if self.prior_embeds is not None and (not isinstance(self.prior_embeds,torch.Tensor) or
                self.prior_embeds.ndim not in (2,3) or self.prior_embeds.shape[-2]<1):
            raise ValueError("native soft role prefix must have shape [P,H] or [1,P,H], P>=1")

    @property
    def instruction(self):
        parts=[self.task] if self.task else []
        if self.role_text:parts.append("私人角色设定："+self.role_text)
        if self.output_instruction:parts.append("对外输出要求："+self.output_instruction)
        return "\n".join(parts)

    def initial_state(self,core,codec):
        if not self.role_text and self.prior_embeds is None:return core.initial_state()
        ids=codec.literal(self.role_text) if self.role_text else None
        return core.initial_state(prior_ids=ids,prior_embeds=self.prior_embeds)


@dataclass(frozen=True,eq=False)
class _SeededChannel(LocalChannel):
    private_seed_text: str = ""

    def initial_state(self,core,codec):
        # Inherit the original KV renderer; only the very first carry sees the seed.
        text="\n".join(v for v in (self.role_text,self.private_seed_text) if v)
        return core.initial_state(prior_ids=codec.literal(text),prior_embeds=self.prior_embeds)


def with_private_seed(channel, seed_text):
    if not isinstance(seed_text,str):raise ValueError("private seed must be text")
    return _SeededChannel(**vars(channel),private_seed_text=seed_text) if seed_text else channel


def frame_channels(specs,private_seed_text=None):
    channels=[LocalChannel(**s) for s in specs]
    owners={c.owner for c in channels}
    if len(owners)!=len(channels) or not channels:raise ValueError("distinct active owners required")
    if private_seed_text is None:return channels
    if not isinstance(private_seed_text,dict) or set(private_seed_text)!=owners:
        raise ValueError("private_seed_text must bind exactly the active owners")
    return [with_private_seed(c,private_seed_text[c.owner]) for c in channels]
