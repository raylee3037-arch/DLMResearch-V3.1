"""Private thought and timed public-draft segments of one native DiffusionGemma stack."""
from dataclasses import dataclass
import math
import json

import numpy as np
import torch
from torch import nn
from safetensors import safe_open

from .backbone import PrivateBackbone, native_shape, load_native_backbone
from .shared_attention import Segment, joint_hidden
from .patch_clock import PatchClock


def _check_index(f):
    if type(f) is not int or f<0:
        raise ValueError("nonnegative integer world frame required")


def initial_canvas(*,frame,owner_seed,vocab_size,clock):
    _check_index(frame)
    if type(owner_seed) is not int or owner_seed<0 or type(vocab_size) is not int or vocab_size<2:
        raise ValueError("expected owner seed and nontrivial vocabulary")
    return tuple(int(x) for f in range(frame,frame+clock.horizon) for x in
                 np.random.default_rng(np.random.SeedSequence([owner_seed,f,0x4650])).integers(
                     vocab_size,size=clock.slots_per_frame))


def shift_canvas(canvas,*,old_frame,new_frame,owner_seed,vocab_size,clock):
    _check_index(old_frame); _check_index(new_frame)
    if new_frame<old_frame or len(canvas)!=clock.canvas_length:
        raise ValueError("incompatible window or backwards motion")
    d=min(new_frame-old_frame,clock.horizon); k=clock.slots_per_frame
    start=new_frame+clock.horizon-d
    return tuple(canvas[d*k:])+tuple(int(x) for f in range(start,new_frame+clock.horizon) for x in
                 np.random.default_rng(np.random.SeedSequence([owner_seed,f,0x4650])).integers(
                     vocab_size,size=k))


@dataclass(frozen=True,eq=False)
class PatchInput:
    prefix: object
    canvas: object
    soft: object
    private: object
    frame: int
    delta_frames: int=0
    soft_valid: tuple|None=None  # valid feedback per absolute frame, not a target occupancy mask
    thought_ids: object=None   # omitted => neutral empty-initial private workspace, never a copy of B
    thought_step: int=0        # owner-local solver clock; NOT an absolute world frame
    think: bool=True
    broadcast: bool=True
    thought_soft: object=None


@dataclass(frozen=True,eq=False)
class PatchReadout:
    logits: torch.Tensor|None       # B-only output; None for a T-only round
    count_logits: torch.Tensor|None # [1, horizon, capacity+1]; 0 is an actual possible decision
    state: torch.Tensor
    thought_logits: torch.Tensor|None=None  # [1, thought_slots, vocab]; never eligible for publication


class PatchDecoder(PrivateBackbone):
    """One frozen native stack, unframed private text, and a (world frame, token slot) draft."""
    continuous_thought=False
    def __init__(self,model,clock,*,state_dim=32,seed=17,thought_slots=None):
        if not isinstance(clock,PatchClock) or model.config.canvas_length!=clock.canvas_length:
            raise ValueError("fixed horizon × per-frame capacity must equal the native canvas length")
        super().__init__(model,state_dim=state_dim,seed=seed)
        self.clock=clock
        self.thought_slots=min(16,self.canvas_length) if thought_slots is None else thought_slots
        if type(self.thought_slots) is not int or not 1<=self.thought_slots<=self.canvas_length:
            raise ValueError("thought_slots must be between 1 and the native canvas capacity")
        h=self.model.config.text_config.hidden_size; k=clock.slots_per_frame
        with torch.random.fork_rng(devices=[]),torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed+1)
            self.time_patch=nn.ModuleDict(dict(coord=nn.Linear(9,h,bias=False),
                                               occupancy=nn.Linear(h,k+1))).float()
            self.stream=nn.ModuleDict(dict(kind=nn.Embedding(2,h),internal=nn.Linear(2,h,bias=False))).float()
            nn.init.normal_(self.stream["kind"].weight,std=.02)
        self.time_patch.to(self.device)
        self.stream.to(self.device)

    def _coordinates(self,r):
        H,K=self.clock.horizon,self.clock.slots_per_frame
        # Scene-relative physical time anchored at frame zero, not wall-clock epoch;
        # native token RoPE is left intact. No future event, known length, or reference word enters.
        t=torch.arange(H,device=self.device,dtype=torch.float64).repeat_interleave(K)
        j=torch.arange(K,device=self.device,dtype=torch.float64).repeat(H)
        dt=self.clock.frame_width_ms/1000.0
        sec=(r.frame+t)*dt
        return torch.stack((t/max(1,H-1), j/max(1,K-1), torch.sin(t*dt),torch.cos(t*dt),
                            torch.sin(sec),torch.cos(sec),torch.sin(sec/32),torch.cos(sec/32),
                            torch.full_like(t,math.log1p(r.delta_frames*dt))),-1).float()

    def _segment_input(self,ids,n,soft,valid=None):
        d=self.model.model.decoder
        if ids is None:
            emb=d.embed_tokens.weight.new_zeros(1,n,d.embed_tokens.weight.shape[-1])
        else:
            ids=self._ids(ids)
            if ids.shape[1]!=n: raise ValueError("wrong token count for this segment")
            emb=d.embed_tokens(ids)
        prior=torch.zeros_like(emb)
        if soft is not None:
            if tuple(soft.shape)!=(1,n,self.vocab_size):
                raise ValueError("invalid segment self-conditioning shape")
            prior=(soft.softmax(-1,dtype=torch.float32).to(emb.dtype) @ d.embed_tokens.weight)*d.embed_tokens.embed_scale
            if valid is not None:
                prior=prior*valid[None,:,None]
        elif valid is not None and valid.any():
            raise ValueError("feedback mask without previous logits")
        return d.self_conditioning(emb,prior)

    def _words(self,h):
        cap=self.model.final_logit_softcapping
        return (self.model.lm_head(h).float()/cap).tanh()*cap

    def _thought_input(self,r,state,tick):
        u=self._segment_input(r.thought_ids,self.thought_slots,r.thought_soft)
        return self.adapter.inject(u,state)+(self.stream["kind"].weight[0]+self.stream["internal"](tick)).to(u.dtype),state

    def _thought_output(self,h,state,tick):
        words=self._words(h)
        obs,_=self.adapter.pool_private(h,state)
        return self.adapter.remember(torch.cat((obs,tick),dim=-1),state),words

    def read_patches(self, requests):
        if not requests or any(not isinstance(r,PatchInput) or not isinstance(n,str) or not n.strip()
                               for n,r in requests.items()) or len({r.frame for r in requests.values()})!=1:
            raise ValueError("named PatchInput requests at one world frame required")
        H,K=self.clock.horizon,self.clock.slots_per_frame
        x,layout,prefixes,states,ticks={},{},{},{},{}
        for owner,r in requests.items():
            _check_index(r.frame);_check_index(r.delta_frames)
            if type(r.thought_step) is not int or r.thought_step<0:
                raise ValueError("thought_step must be a nonnegative private step index")
            if type(r.think) is not bool or type(r.broadcast) is not bool or not (r.think or r.broadcast):
                raise ValueError("an active owner needs thought or broadcast work")
            if r.private.shape!=(1,self.state_dim): raise ValueError("bad private carry shape")
            state=r.private.to(device=self.device,dtype=torch.float32)
            t,b=(owner,"T"),(owner,"B")
            # Only thought sees the carry and internal age; thinking has no frame feature.
            tick=state.new_tensor([[math.log1p(r.thought_step),r.thought_step/(1+r.thought_step)]])
            kind=self.stream["kind"].weight
            x[t],state=self._thought_input(r,state,tick)
            layout[t]=Segment(owner,hold=not r.think)
            if r.broadcast:
                if r.canvas is None: raise ValueError("broadcast work needs an existing rolling draft")
                valid=None
                if r.soft_valid is not None:
                    if len(r.soft_valid)!=H or any(type(v) is not bool for v in r.soft_valid):
                        raise ValueError("feedback mask must describe all patches")
                    valid=torch.tensor(r.soft_valid,device=self.device).repeat_interleave(K)
                u=self._segment_input(r.canvas,H*K,r.soft,valid)
                x[b]=u+(kind[1]+self.time_patch["coord"](self._coordinates(r))).to(u.dtype)[None,:,:]
                layout[b]=Segment(owner,reads=(t,))
            prefixes[owner]=r.prefix;states[owner]=state;ticks[owner]=tick
        # Layer l+1 broadcast queries can read layer l thought; they do not see a
        # discrete thought token sampled by the caller after this forward returns.
        hidden=joint_hidden(self.model,prefixes,x,layout=layout)
        out={}
        for owner,r in requests.items():
            state=states[owner]; th=word=counts=None
            if r.think:
                state,th=self._thought_output(hidden[owner,"T"],state,ticks[owner])
            if r.broadcast:
                h=hidden[owner,"B"]
                word=self._words(h).reshape(1,H,K,-1)
                counts=self.time_patch["occupancy"](h.reshape(1,H,K,-1).float().mean(2))
            out[owner]=PatchReadout(word,counts,state,th)
        return out


FORMAT="dlmresearch.decoder1.thought-broadcast-patch/2"


def _active(core):
    return {name:p for name,p in core.named_parameters() if p.requires_grad}


def load_patch_adapter(model,path,*,clock,backbone_id):
    return _load_for(model,path,clock,backbone_id,FORMAT,PatchDecoder)


def _load_for(model,path,clock,backbone_id,fmt,cls):
    with safe_open(str(path),framework="pt",device="cpu") as f:
        m=f.metadata() or {}
        if (not backbone_id or m.get("format")!=fmt or m.get("backbone_id")!=backbone_id
              or json.loads(m["shape"])!=native_shape(model) or json.loads(m["clock"])!=clock.as_dict()):
            raise ValueError("incompatible patch adapter identity, native shape or physical grid")
        core=cls(model,clock,**json.loads(m["config"])); target=_active(core)
        if set(target)!=set(f.keys()):raise ValueError("incomplete or unexpected patch parameters")
        with torch.no_grad():
            for k,p in target.items():
                v=f.get_tensor(k)
                if v.dtype!=p.dtype or v.shape!=p.shape or not v.isfinite().all():
                    raise ValueError("invalid patch parameter: "+k)
                p.copy_(v)
    return core.eval()


def load_patch_candidate(model_dir,*,clock,adapter=None,backbone_id=None,device="cuda:0",seed=17):
    return _candidate_for(PatchDecoder,load_patch_adapter,FORMAT,model_dir,clock,adapter,backbone_id,device,seed)


def _candidate_for(cls,load,fmt,model_dir,clock,adapter,backbone_id,device,seed):
    model,codec,info=load_native_backbone(model_dir,backbone_id=backbone_id,device=device,require_revision=adapter is not None)
    core=(load(model,adapter,clock=clock,backbone_id=info["backbone_id"])
          if adapter is not None else cls(model,clock,seed=seed).eval())
    return core,codec,info|{
        "mode":"patch_adapter" if adapter is not None else "seeded_patch","adapter_path":str(adapter) if adapter else None,
        "grid":clock.as_dict(),"seed":core.seed,"architecture":fmt,"thought_slots":core.thought_slots,
        "scheme":"plan1"}
