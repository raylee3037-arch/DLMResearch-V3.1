"""Native DiffusionGemma joint attention; domain names and readout policy belong to callers.

Each owner brings its independently encoded, unpadded prefix. One or more named
segments can use it. No time, publication, sampling or recurrent-state updates here.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Hashable, Mapping

import torch
from torch import Tensor
from transformers import __version__ as hf_version


@dataclass(frozen=True)
class Prefix:
    cache: object
    length: int  # original position count, not the possibly truncated sliding-layer KV length


def prefill_text(model, ids: Tensor):
    """Independently prefill ONE owner's legal text, never the concatenation of all domains."""
    if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
        raise ValueError("prefill expects one nonempty, unpadded domain")
    return model.model.encoder(input_ids=ids, use_cache=True, return_dict=True), ids.shape[1]


@dataclass(frozen=True)
class Segment:
    prefix: str
    reads: tuple = ()   # additional live segment keys; the local segment is always bidirectional
    hold: bool = False  # immutable source at every layer, not updated by prefix/live context


def _mask(prefix_keys, lengths, ranges, layout, hidden):
    # Columns: [one prefix KV per owner | live segments].
    past = sum(lengths)
    n = hidden.shape[1]
    active = torch.zeros(n, past+n, device=hidden.device, dtype=torch.bool)
    start = 0
    prefix_ranges = {}
    for owner, length in zip(prefix_keys, lengths):
        prefix_ranges[owner] = slice(start,start+length)
        start += length
    for key,spec in layout.items():
        q = ranges[key]
        if not spec.hold:
            active[q,prefix_ranges[spec.prefix]] = True
        for source in (key,*spec.reads):
            s = ranges[source]
            active[q,past+s.start:past+s.stop] = True
    return hidden.new_zeros(1, 1, n, active.shape[-1]).masked_fill(~active[None,None], -torch.inf)


def joint_hidden(model, prefixes: Mapping[str, Prefix], canvases: Mapping[Hashable, Tensor],
                 *, layout: Mapping[Hashable, Segment]) -> dict[Hashable, Tensor]:
    """One native stack traversal with explicit owner-local segments and read edges.

    Each owner reads its own prefetched prefix. A live read is legal only within
    that owner: public cross-owner information enters through later frame prefixes.
    Q/K/V projections remain those of the native backbone.
    """
    if (hf_version != "5.11.0" or model.config.model_type != "diffusion_gemma" or
            model.config.text_config._attn_implementation != "eager"):
        raise ValueError("joint_hidden requires eager DiffusionGemma under Transformers 5.11.0")
    owners = tuple(canvases)
    if not owners or not prefixes or any(not isinstance(o,str) or not o for o in prefixes):
        raise ValueError("each prefix must name its owner")
    if (set(layout) != set(owners)
            or any(not isinstance(s, Segment) or s.prefix not in prefixes or type(s.hold) is not bool
                   or not set(s.reads) <= set(owners) or (s.hold and s.reads) for s in layout.values())
            or {s.prefix for s in layout.values()} != set(prefixes)):
        raise ValueError("inconsistent owner segment layout")
    if any(layout[source].prefix != spec.prefix for spec in layout.values() for source in spec.reads):
        raise ValueError("private live segments cannot cross owner boundaries")
    prefix_keys = tuple(prefixes)
    d = model.model.decoder
    native = int(model.config.canvas_length)
    width = d.embed_tokens.weight.shape[1]
    positions, ranges = [], {}
    offset = 0
    for owner in owners:
        x = canvases[owner]
        p = prefixes[layout[owner].prefix]
        if (x.ndim!=3 or x.shape[0]!=1 or x.shape[2]!=width or not 1<=x.shape[1]<=native
                or p.length<1):
            raise ValueError("bad prefix, segment width or native canvas geometry")
        n = x.shape[1]
        # RoPE is segment-local linguistic position, never a packed offset or a world frame.
        positions.append(torch.arange(p.length, p.length+n, device=x.device))
        ranges[owner] = slice(offset,offset+n)
        offset += n
    hidden = torch.cat([canvases[name] for name in owners],dim=1)
    initial = hidden
    held = None
    if any(s.hold for s in layout.values()):
        held = torch.zeros(1,offset,1,device=hidden.device,dtype=torch.bool)
        for name,s in layout.items():
            if s.hold: held[:,ranges[name]] = True
    pos = torch.cat(positions).unsqueeze(0)
    rope = {kind:d.rotary_emb(hidden,pos,kind) for kind in d.unique_layer_types}
    masks = {}
    for i, layer in enumerate(d.layers[:d.text_config.num_hidden_layers]):
        kind = d.text_config.layer_types[i]
        cached = [prefixes[name].cache.layers[i] for name in prefix_keys]
        keys, values = [c.keys for c in cached], [c.values for c in cached]
        lengths = tuple(k.shape[-2] for k in keys)  # sliding and full attention can differ
        if lengths not in masks:
            masks[lengths] = _mask(prefix_keys,lengths,ranges,layout,hidden)
        # The pinned native layer reads .layers[i].{keys,values} without mutating them.
        joined = SimpleNamespace(keys=torch.cat(keys,2), values=torch.cat(values,2))
        cache = SimpleNamespace(layers={i:joined})
        hidden = layer(hidden,position_embeddings=rope[kind],attention_mask=masks[lengths],
                       position_ids=pos,past_key_values=cache)
        # An unclocked segment is a read-only view of its stored state. Its
        # hypothetical update cannot reach another query in a subsequent layer.
        if held is not None: hidden = torch.where(held,initial,hidden)
    hidden = d.norm(hidden)
    return {name:hidden[:,ranges[name]] for name in owners}
