"""Frozen native backbone and owner-local recurrent adapter."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
from transformers import __version__ as hf_version

from .shared_attention import Prefix, prefill_text
from .native_codec import NativeTextCodec


class PrivateAdapter(nn.Module):
    """One low-dimensional recurrent memory per actor; all actors share weights."""
    def __init__(self, hidden, rank):
        super().__init__()
        self.to_canvas = nn.Linear(rank, hidden, bias=False)
        self.accept_state = nn.Linear(hidden, 1)
        self.read_keys = nn.Linear(hidden, rank, bias=False)
        self.read_query = nn.Linear(rank, rank)
        self.read_values = nn.Linear(hidden, rank, bias=False)
        self.remember = nn.GRUCell(rank + 2, rank)

    def inject(self, embedded, state):
        # Only plan 1 converts carry into a private word-canvas input here.
        gate = self.accept_state(embedded.float()).sigmoid()
        delta = 0.1 * gate * self.to_canvas(state).unsqueeze(1)
        return embedded + delta.to(embedded.dtype)

    def pool_private(self, hidden, state):
        """Compress only the local material supplied by the caller, in the carry's coordinates."""
        h = hidden.float()
        values = torch.tanh(self.read_values(h))
        keys = self.read_keys(h)
        score = (keys * self.read_query(state).unsqueeze(1)).sum(-1) / math.sqrt(state.shape[-1])
        obs = torch.bmm(torch.softmax(score, dim=-1).unsqueeze(1), values).squeeze(1)
        return obs, keys


class PrivateBackbone(nn.Module):
    """One frozen native LM; only explicitly added adapter modules are trainable."""
    def __init__(self, model, state_dim=32, seed=17):
        super().__init__()
        if hf_version != "5.11.0" or model.config.model_type != "diffusion_gemma":
            raise ValueError("requires the pinned Transformers 5.11.0 DiffusionGemma text architecture")
        if type(state_dim) is not int or state_dim < 1:
            raise ValueError("positive private state dimension required")
        self.model = model.requires_grad_(False).eval()
        self.state_dim, self.seed = state_dim, seed
        self.canvas_length = int(model.config.canvas_length)
        self.vocab_size = int(model.config.text_config.vocab_size)
        # Construct the small adapter on CPU, without consuming external RNG
        # streams or initializing unrelated CUDA devices.
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            self.adapter = PrivateAdapter(model.config.text_config.hidden_size, state_dim).float()
        self.adapter.to(self.device)

    def train(self, mode=True):
        super().train(mode)
        self.model.eval()
        return self

    @property
    def device(self):
        return self.model.model.decoder.embed_tokens.weight.device

    def _ids(self, ids):
        z = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        if z.ndim == 1:
            z = z.unsqueeze(0)
        if z.ndim!=2 or z.shape[0]!=1 or not z.shape[1]:
            raise ValueError("one nonempty unpadded actor sequence required")
        return z

    def _encode_private(self, ids, prior_embeds):
        """Frozen native encoder. Soft slots carry *inputs*, not other actors' K/V or thoughts."""
        enc = self.model.model.encoder
        ids = None if ids is None else self._ids(ids)
        if prior_embeds is None:  # preserve the stock text-only encoder entry
            if ids is None:
                raise ValueError("empty private prefix")
            return prefill_text(self.model, ids)
        lm = enc.language_model
        p = torch.as_tensor(prior_embeds,device=self.device)
        if p.ndim == 2:
            p = p.unsqueeze(0)
        if (p.ndim!=3 or p.shape[0]!=1 or p.shape[1]<1 or p.shape[2]!=lm.embed_tokens.weight.shape[1]
                or not p.is_floating_point()):
            raise ValueError("prior_embeds must be floating [P,H] or [1,P,H] native encoder input embeddings")
        p = p.to(dtype=lm.embed_tokens.weight.dtype)
        if not torch.isfinite(p).all():
            raise ValueError("private prior embeddings must be finite in the backbone dtype")
        # The outer multimodal wrapper would scan continuous inputs for image placeholders;
        # these slots are explicitly TEXT-encoder-space inputs, so call its native LM directly.
        embeds = p if ids is None else torch.cat((p,lm.embed_tokens(ids)),dim=1)
        if embeds.shape[1]+self.canvas_length>lm.config.max_position_embeddings:
            raise ValueError("private soft slots, text and canvas exceed the model context")
        return lm(inputs_embeds=embeds,use_cache=True,return_dict=True), embeds.shape[1]

    def prefill(self, ids, *, prior_embeds=None) -> Prefix:
        """ids contains only this actor's private role, task and public history as of this frame.

        Optional private soft slots are retained in KV when public events rebuild the prefix.
        Specify vectors in the same already-scaled input space as encoder.embed_tokens(ids).
        """
        out, length = self._encode_private(ids,prior_embeds)
        return Prefix(out.past_key_values,length)

    def initial_state(self, *, prior_ids=None, prior_embeds=None):
        """One initial carry from the owner's private prior, independent of world time.

        Only use private role tokens / embeddings available at initialization (not a rendered
        world history or a later broadcast). None/None is the exact zero carry.
        Uses the adapter's existing local observation coordinates; no new checkpoint weights.
        """
        zero = self.adapter.to_canvas.weight.new_zeros(1,self.state_dim)
        if prior_ids is None and prior_embeds is None:
            return zero
        out, _ = self._encode_private(prior_ids,prior_embeds)
        return self.adapter.pool_private(out.last_hidden_state,zero)[0]


def native_shape(model):
    cfg = model.config
    t = cfg.text_config
    return [t.hidden_size, t.vocab_size, t.num_hidden_layers, cfg.canvas_length]


def _local_backbone_source(model_dir):
    """Identify a revision-bound HF snapshot or recognized local conversion receipt."""
    path=Path(model_dir).absolute()
    ready=path/"READY.json"
    cloud=path/"C13_BF16_READY.json"
    if cloud.is_file():
        if ready.exists() or (path/"PRECISION.md").exists():
            raise ValueError("mixed official BF16 and converted snapshot markers")
        r=json.loads(cloud.read_text(encoding="utf-8-sig"))
        if (any(not isinstance(r.get(k),str) or not r[k].strip() for k in ("repo","revision"))
            or r.get("precision")!="official BF16" or
            any(type(r.get(k))!=int or r[k]<=0 for k in ("files","verified_bytes","tensor_names"))):
            raise ValueError("incomplete official BF16 stager receipt")
        return r["repo"]+"@"+r["revision"],"official_repository_snapshot"
    if ready.is_file():
        r=json.loads(ready.read_text(encoding="utf-8-sig"))
        if (not isinstance(r.get("model"),str) or not r["model"].strip() or
            not isinstance(r.get("source_revision"),str) or not r["source_revision"].strip()):
            raise ValueError("READY.json must identify model and source_revision")
        return (r["model"]+"@"+r["source_revision"],
                "converted_"+str(r.get("dtype")) if r.get("converted_locally") is True else "project_snapshot")
    for p in (path,path.resolve()):
        if p.parent.name=="snapshots" and p.parent.parent.name.startswith("models--"):
            return p.parent.parent.name.removeprefix("models--").replace("--","/")+"@"+p.name,"official_repository_snapshot"
    return None,"unverified_local_path"


def load_native_backbone(model_dir, *, backbone_id=None, device="cuda:0", require_revision=False):
    """Load the staged HF weights and text codec without instantiating a candidate decoder."""
    from transformers import AutoTokenizer, DiffusionGemmaForBlockDiffusion
    path = Path(model_dir)
    observed, storage_source = _local_backbone_source(path)
    if observed and backbone_id and observed != backbone_id:
        raise ValueError("local snapshot conflicts with backbone_id")
    if require_revision and observed is None:
        raise ValueError("a patch adapter requires a revision-bound local backbone")
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        str(path), local_files_only=True, dtype=torch.bfloat16, device_map={"":device},
        attn_implementation="eager").eval()
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    codec = NativeTextCodec(tok, eos_token_ids=model.generation_config.eos_token_id,
                            canvas_length=model.config.canvas_length, vocab_size=model.config.text_config.vocab_size)
    return model, codec, dict(backbone_id=observed or backbone_id, model_dir=str(path.resolve()),
        snapshot_identity_verified=observed is not None, backbone_storage_source=storage_source,
        backbone_compute_dtype=str(next(model.parameters()).dtype), device=str(device))
