"""Causal rolling frame-patch world: no event or label enters its own frame's forward."""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections.abc import Mapping

import numpy as np
import torch

from .frame_view import FrameEvent,canonical_events,frame_prefill
from .patch_model import PatchInput,initial_canvas,shift_canvas
from .shared_sampler import sample


@dataclass(frozen=True,eq=False)
class PatchDomain:
    private: object
    z: tuple
    anchor: int
    ks: tuple                # independent denoising progress for each absolute frame patch
    best: tuple              # previous per-patch best word tuples for stable-stop comparison
    soft: object=None
    soft_valid: tuple=()
    cycles: tuple=()         # number of re-openings after finishing a private solver cycle
    last_read: int|None=None
    version: int=-1
    thought_step: int=0     # advances only on a private solver step; never a physical clock
    thought_version: int=0  # private-only invalidation of older proposals
    broadcast_thought_version: int=0


@dataclass(frozen=True)
class PatchProposal:
    frame:int
    read_frame:int
    version:int
    ids:tuple
    thought_version:int=0


@dataclass(frozen=True)
class PatchPublication:
    owner:str
    frame:int
    ids:tuple
    text:str
    event_id:str


@dataclass(frozen=True)
class PatchOutcome:
    owner:str
    frame:int
    status:str
    read_frame:int|None
    version:int
    count:int|None


class PatchWorld:
    def __init__(self,core,codec,channels,*,seeds,steps=8,sampler=None):
        specs=tuple(channels)
        if not specs or len({c.owner for c in specs})!=len(specs) or set(seeds)!={c.owner for c in specs}:
            raise ValueError("specify all distinct local channels and seeds")
        if type(steps) is not int or steps<1:raise ValueError("positive solver budget required")
        if any(type(s) is not int or s<0 for s in seeds.values()):raise ValueError("invalid private seed")
        self.core,self.codec,self.clock=core,codec,core.clock
        self.sampler,self.seeds,self.steps=sampler or sample,dict(seeds),steps
        self.channels={c.owner:c for c in specs}
        H=self.clock.horizon
        self.thought_slots=core.thought_slots
        self.continuous_thought=core.continuous_thought
        if self.thought_slots != 0 or self.continuous_thought is not True:
            raise ValueError("expected a continuous private-state model")
        self.domains={n:PatchDomain(c.initial_state(core,codec),
            initial_canvas(frame=0,owner_seed=seeds[n],vocab_size=core.vocab_size,clock=self.clock),
            0,(0,)*H,((),)*H,soft_valid=(False,)*H,cycles=(0,)*H)
            for n,c in self.channels.items()}
        self.frame=-1
        self.transcript=self.public=self.outcomes=()
        self._keys=frozenset();self._prefix={};self._plans={}
        self._emitted={n:((),"") for n in self.channels}

    def fork(self):
        other=object.__new__(type(self));other.__dict__=self.__dict__.copy()
        for k in ("domains","_plans","_prefix","_emitted"):setattr(other,k,getattr(self,k).copy())
        return other

    def _roll(self,n,f,d):
        H,K=self.clock.horizon,self.clock.slots_per_frame
        jump=min(f-d.anchor,H)
        if jump<0:raise ValueError("no backwards canvas shifts")
        if jump:
            z=shift_canvas(d.z,old_frame=d.anchor,new_frame=f,owner_seed=self.seeds[n],
                           vocab_size=self.core.vocab_size,clock=self.clock)
            sc=None
            if d.soft is not None and jump<H:
                cut=jump*K
                sc=torch.cat((d.soft[:,cut:],torch.zeros_like(d.soft[:,:cut])),dim=1)
            d=replace(d,z=z,anchor=f,ks=d.ks[jump:]+(0,)*jump,best=d.best[jump:]+((),)*jump,
                      cycles=d.cycles[jump:]+(0,)*jump,soft=sc,
                      soft_valid=d.soft_valid[jump:]+(False,)*jump)
        if d.version!=len(self.transcript) or d.broadcast_thought_version!=d.thought_version:
            d=replace(d,soft=None,soft_valid=(False,)*H,best=((),)*H)
        return d

    def _thought_write(self,d,o):
        if o.thought_logits is not None or o.state.shape!=d.private.shape:
            raise ValueError("continuous thought must return a private state, not vocabulary scores")
        return replace(d,private=o.state,thought_step=d.thought_step+1,
                       thought_version=d.thought_version+1)

    def _work(self,broadcast,think,f,private_inputs):
        H,K=self.clock.horizon,self.clock.slots_per_frame;version=len(self.transcript)
        req={}
        for n in sorted(broadcast|think):
            d=self.domains[n]
            if n in broadcast:d=self._roll(n,f,d)
            self.domains[n]=d
            if n not in self._prefix or self._prefix[n][0]!=version:
                # The initial private carry already encodes role_text/soft role/one-off seeds.
                # Do not copy them into the B-accessible public-history prefix as a shortcut.
                channel=replace(self.channels[n],role_text="",prior_embeds=None)
                self._prefix[n]=(version,frame_prefill(self.core,self.codec,channel,self.transcript))
            req[n]=PatchInput(self._prefix[n][1],d.z,d.soft,d.private,f,f-(d.last_read or 0),d.soft_valid,
                         thought_step=d.thought_step,think=n in think,
                         broadcast=n in broadcast,
                         private_ids=private_inputs.get(n) if private_inputs else None)
        reads=self.core.read_patches(req)
        if set(reads)!=set(req):raise RuntimeError("incomplete joint denoising read")
        for n,o in reads.items():
            d=self.domains[n]
            if not torch.isfinite(o.state).all(): raise ValueError("invalid private carry")
            if n in think:d=self._thought_write(d,o)
            if n not in broadcast:
                self.domains[n]=d
                continue
            if (o.logits.shape!=(1,H,K,self.core.vocab_size) or o.count_logits.shape!=(1,H,K+1)
                    or not torch.isfinite(o.count_logits).all()):
                raise ValueError("invalid patch readout")
            raw=o.logits[0].detach().float()
            if not torch.isfinite(raw).all():raise FloatingPointError("nonfinite word readout")
            array=raw.contiguous().cpu().numpy()
            lengths=o.count_logits[0].detach().argmax(-1).tolist()
            all_z=[];ks=[];bests=[];sc=[];sc_valid=[];cycles=[]
            for j in range(H):
                base_k=d.ks[j]
                # Finished private guesses may be revised after the world advances;
                # a new solver cycle retains hard evidence, never reinitializes its existing words.
                restart=base_k>=self.steps
                cycle=d.cycles[j]+int(restart)
                seed=int(np.random.SeedSequence([self.seeds[n],f+j,cycle]).generate_state(1)[0])
                z,best,k,inv,stop=self.sampler(array[j],0 if restart else base_k,self.steps,seed,
                                               () if restart else d.best[j])
                all_z.extend(z);ks.append(self.steps if stop else k);bests.append(tuple(map(int,best)))
                sc.append(raw[j]*inv);sc_valid.append(not bool(stop));cycles.append(cycle)
                # T and B outputs of a joint round are siblings, not sequentially sampled.
                # They are published atomically to this owner's new private generation.
                self._plans[n,f+j]=PatchProposal(f+j,f,version,bests[-1][:lengths[j]],d.thought_version)
            self.domains[n]=replace(d,z=tuple(map(int,all_z)),ks=tuple(ks),
                cycles=tuple(cycles),best=tuple(bests),soft=torch.cat(sc,dim=0)[None] if any(sc_valid) else None,
                soft_valid=tuple(sc_valid),last_read=f,version=version,broadcast_thought_version=d.thought_version)

    def _settle(self,n,f):
        ver=len(self.transcript);p=self._plans.pop((n,f),None)
        def result(status,count=None):
            return PatchOutcome(n,f,status,None if p is None else p.read_frame,ver,count)
        if p is None:return result("no_proposal"),None
        if p.version!=ver:return result("stale_proposal"),None
        if p.thought_version!=self.domains[n].thought_version:return result("stale_private_proposal"),None
        if not p.ids:return result("predicted_empty",0),None
        if any(self.codec.is_eog(i) for i in p.ids):return result("invalid_public_control",len(p.ids)),None
        prev_ids,prev_text=self._emitted[n]
        joined=prev_ids+p.ids
        ids,status=self.codec.answer_surface(joined,None)
        full=self.codec.text(joined)
        if status!="text" or tuple(ids)!=joined or not full.startswith(prev_text) or len(full)<=len(prev_text) or "\ufffd" in full:
            return result("invalid_public_text",len(p.ids)),None
        self._emitted[n]=joined,full
        return result("published",len(p.ids)),PatchPublication(n,f,p.ids,full[len(prev_text):],f"patch/{f}")

    def _tick(self,f,work,thought_work,external,private_inputs=None):
        for i in range(max((*work.values(),*thought_work.values()),default=0)):
            self._work({n for n,v in work.items() if v>i},{n for n,v in thought_work.items() if v>i},
                       f,private_inputs if i==0 else None)
        outcomes=[];published=[]
        for n in sorted(self.channels):
            result,p=self._settle(n,f);outcomes.append(result)
            if p is not None:published.append(p)
        rows=canonical_events((*external,*(FrameEvent(f,p.owner,p.event_id,p.text,"generated")
                                                        for p in published)))
        keys={(e.source,e.event_id) for e in rows}
        if keys&self._keys:raise ValueError("duplicate public source/event identity")
        self._keys=self._keys|keys
        self.transcript+=rows;self.public+=tuple(published);self.outcomes+=tuple(outcomes);self.frame=f

    def advance(self,frame,*,work=None,thought_work=None,external=(),private_inputs=None):
        """Advance the world, then commit valid public proposals at the closing boundary.

        work grants broadcast reads; thought_work independently grants private updates.
        If omitted, thought_work uses work. Neither budget forces a publication.
        """
        if type(frame) is not int or frame<=self.frame:raise ValueError("frame must advance")
        work={} if work is None else work
        if thought_work is None:thought_work=work
        for costs in (work,thought_work):
            if not isinstance(costs,Mapping) or not set(costs)<=set(self.channels) or any(
                type(c) is not int or c<0 for c in costs.values()):raise ValueError("invalid compute allocation")
        if private_inputs is not None:
            if (not isinstance(private_inputs,Mapping) or not set(private_inputs)<=set(self.channels)
                    or any(not thought_work.get(n) or not isinstance(ids,(tuple,list)) or not ids or
                           any(type(i) is not int or not 0<=i<self.core.vocab_size for i in ids)
                           for n,ids in private_inputs.items())):
                raise ValueError("private inputs need a known owner with private work and valid IDs")
        external=tuple(external)
        if any(not isinstance(e,FrameEvent) or e.frame!=frame or e.kind=="generated" for e in external):
            raise ValueError("external must be current-frame exogenous public text")
        shadow=self.fork();start=len(self.public)
        for f in range(self.frame+1,frame):
            shadow._tick(f,{},{},())
        shadow._tick(frame,work,thought_work,external,private_inputs)
        self.__dict__.update(shadow.__dict__)
        return self.public[start:]
