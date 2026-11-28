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
    thought_ids: tuple=()    # separate from the absolute-frame-indexed broadcast windows
    thought_step: int=0     # advances only on a private solver step; never a physical clock
    thought_version: int=0  # private-only invalidation of older proposals
    thought_k: int=0
    thought_best: tuple=()
    thought_soft: object=None
    thought_cycle: int=0
    thought_public_version: int=-1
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
        if type(self.thought_slots) is not int or self.thought_slots<1 or self.continuous_thought is not False:
            raise ValueError("expected a discrete private thought canvas")
        self.domains={n:PatchDomain(c.initial_state(core,codec),
            initial_canvas(frame=0,owner_seed=seeds[n],vocab_size=core.vocab_size,clock=self.clock),
            0,(0,)*H,((),)*H,soft_valid=(False,)*H,cycles=(0,)*H,
            thought_ids=tuple(map(int,np.random.default_rng(np.random.SeedSequence(
                [seeds[n],0x5448])).integers(core.vocab_size,size=self.thought_slots))))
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

    def _thought_write(self,n,d,o,public_version):
        raw=o.thought_logits
        if (raw is None or raw.shape!=(1,self.thought_slots,self.core.vocab_size)
                or not torch.isfinite(raw).all()):
            raise ValueError("invalid private word readout")
        raw=raw[0].detach().float()
        restart=d.thought_k>=self.steps
        cycle=d.thought_cycle+int(restart)
        seed=int(np.random.SeedSequence([self.seeds[n],0x5448,cycle]).generate_state(1)[0])
        z,best,k,inv,stop=self.sampler(raw.contiguous().cpu().numpy(),0 if restart else d.thought_k,
                                      self.steps,seed,() if restart else d.thought_best)
        return replace(d,private=o.state,thought_ids=tuple(map(int,best if stop else z)),
                       thought_step=d.thought_step+1,thought_version=d.thought_version+1,
                       thought_soft=None if stop else (raw*inv)[None],thought_best=tuple(map(int,best)),
                       thought_k=self.steps if stop else k,thought_cycle=cycle,thought_public_version=public_version)

    def _work(self,broadcast,think,f):
        H,K=self.clock.horizon,self.clock.slots_per_frame;version=len(self.transcript)
        req={}
        for n in sorted(broadcast|think):
            d=self.domains[n]
            if n in broadcast:d=self._roll(n,f,d)
            if n in think and d.thought_public_version!=version:
                d=replace(d,thought_soft=None,thought_best=())
            self.domains[n]=d
            if n not in self._prefix or self._prefix[n][0]!=version:
                # The initial private carry already encodes role_text/soft role/one-off seeds.
                # Do not copy them into the B-accessible public-history prefix as a shortcut.
                channel=replace(self.channels[n],role_text="",prior_embeds=None)
                self._prefix[n]=(version,frame_prefill(self.core,self.codec,channel,self.transcript))
            req[n]=PatchInput(self._prefix[n][1],d.z,d.soft,d.private,f,f-(d.last_read or 0),d.soft_valid,
                         thought_ids=d.thought_ids,thought_step=d.thought_step,think=n in think,
                         broadcast=n in broadcast,thought_soft=d.thought_soft)
        reads=self.core.read_patches(req)
        if set(reads)!=set(req):raise RuntimeError("incomplete joint denoising read")
        for n,o in reads.items():
            d=self.domains[n]
            if not torch.isfinite(o.state).all(): raise ValueError("invalid private carry")
            if n in think:d=self._thought_write(n,d,o,version)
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

    def _tick(self,f,work,thought_work,external):
        for i in range(max((*work.values(),*thought_work.values()),default=0)):
            self._work({n for n,v in work.items() if v>i},{n for n,v in thought_work.items() if v>i},
                       f)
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

    def advance(self,frame,*,work=None,thought_work=None,external=()):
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
        external=tuple(external)
        if any(not isinstance(e,FrameEvent) or e.frame!=frame or e.kind=="generated" for e in external):
            raise ValueError("external must be current-frame exogenous public text")
        shadow=self.fork();start=len(self.public)
        for f in range(self.frame+1,frame):
            shadow._tick(f,{},{},())
        shadow._tick(frame,work,thought_work,external)
        self.__dict__.update(shadow.__dict__)
        return self.public[start:]
