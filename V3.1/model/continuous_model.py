"""Plan 3: one native text canvas for speech; one continuous recurrent state per actor.

The single private query is not a vocabulary position. A private observation is
consumed in order once on a thought update, never appended to the public encoder KV.
"""
import torch
from torch import nn

from .patch_model import BroadcastPatchDecoder, _candidate_for, _load_for


FORMAT = "dlmresearch.decoder1.continuous-private-broadcast/1"


class ContinuousPatchDecoder(BroadcastPatchDecoder):
    continuous_thought = True

    def __init__(self,model,clock,*,state_dim=32,seed=17):
        super().__init__(model,clock,state_dim=state_dim,seed=seed)
        # This adapter folds a private observation into state; there is no private LM head.
        with torch.random.fork_rng(devices=[]),torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed+2)
            self.private_input=nn.GRUCell(state_dim,state_dim).float()
        self.private_input.to(self.device)
        self.adapter.accept_state.requires_grad_(False)  # the private query reads state directly

    def _thought_input(self,r,state,tick):
        if r.private_ids is not None:
            if (not r.think or not isinstance(r.private_ids,(tuple,list)) or not r.private_ids
                    or any(type(i) is not int or not 0<=i<self.vocab_size for i in r.private_ids)):
                raise ValueError("private observation requires a real thinking step and valid token IDs")
            # Fold native token embeddings in sequence order rather than averaging the
            # utterance. Only the continuous result enters the owner's private query.
            d=self.model.model.decoder
            e=d.embed_tokens(self._ids(r.private_ids))
            for cue in self.adapter.read_values(e.float()).tanh().unbind(dim=1):
                state=self.private_input(cue,state)
        q=self.stream["kind"].weight[0]+self.adapter.to_canvas(state)+self.stream["internal"](tick)
        return q[:,None,:].to(self.model.model.decoder.embed_tokens.weight.dtype),state

    def _thought_output(self,h,state,tick):
        obs=self.adapter.read_values(h[:,0,:].float()).tanh()
        return self.adapter.remember(torch.cat((obs,tick),dim=-1),state),None


def load_continuous_adapter(model,path,*,clock,backbone_id):
    return _load_for(model,path,clock,backbone_id,FORMAT,ContinuousPatchDecoder)


def load_continuous_candidate(model_dir,*,clock,adapter=None,backbone_id=None,device="cuda:0",seed=17):
    return _candidate_for(ContinuousPatchDecoder,load_continuous_adapter,FORMAT,
                          model_dir,clock,adapter,backbone_id,device,seed)
