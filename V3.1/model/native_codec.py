"""Text-only DiffusionGemma token conventions; never runs or retains the model."""

def _surface(ids, kind, text, end_token=None):
    if end_token is not None and kind(end_token)!=4: return (),"nontext_control"
    exposed=[]; thought=None; removed=False
    for t in ids:
        k=kind(t)
        if k==1:
            if thought is not None: return (),"unsupported_channel"
            thought=[]
        elif k==2:
            if thought is None or not text(thought).startswith("thought\n"):
                return (),"unsupported_channel"
            thought=None; removed=True
        elif k!=0:
            return (),"nontext_control"
        elif thought is not None:
            thought.append(t)
        else: exposed.append(t)
    if thought is not None: return (),"unclosed_channel"
    return tuple(exposed),"thought_removed" if removed else "text"

def _literal(ids,kind,piece,encode):
    # parse_special=False still recognizes USER_DEFINED channel/tool tags in this converter.
    # Spell a collided control token with ordinary source characters; never inject a control ID.
    out=[]
    for t in ids:
        if not kind(t): out.append(t); continue
        spelling=piece(t)
        spelled=tuple(i for char in spelling for i in encode(char))
        if not spelled or any(kind(i) for i in spelled): raise ValueError("cannot encode control spelling literally")
        out.extend(spelled)
    return tuple(out)


class NativeTextCodec:
    def __init__(self,tok,*,eos_token_ids,canvas_length,vocab_size,max_prefix=512):
        self.tok=tok
        self.canvas_length,self.vocab_size,self.max_prefix=canvas_length,vocab_size,max_prefix
        self.n_ctx=max_prefix+canvas_length
        ends=eos_token_ids
        if not isinstance(ends,(list,tuple)):raise ValueError("load the complete model generation_config.json: missing stop list")
        self.eog=set(ends)
        v=tok.get_vocab()
        self.special=set(tok.all_special_ids)|{idx for k,idx in v.items() if k.startswith("<unused") or k=="[multimodal]"}
        self.start=v["<|channel>"];self.end=v["<channel|>"];self.eot=v["<turn|>"];self.ordinary_end={self.eot,v["<eos>"]}
        if not self.ordinary_end<=self.eog: raise ValueError("unknown model EOS convention")
        self.pre=self.raw_ids("<bos><|turn>user\n")
        self.post=self.raw_ids("<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
    def raw_ids(self,text):return tuple(self.tok.encode(text,add_special_tokens=False))
    def kind(self,i):
        if i==self.start:return 1
        if i==self.end:return 2
        if i in self.ordinary_end:return 4
        return 3 if i in self.special else 0
    def literal(self,text):
        return _literal(self.raw_ids(text),self.kind,lambda i:self.tok.convert_ids_to_tokens(i),self.raw_ids)
    def prompt_tokens(self,text):
        if not isinstance(text,str) or not text.strip():raise ValueError("empty personal view")
        h=(*self.pre,*self.literal(text.strip()),*self.post)
        if len(h)>self.max_prefix:raise ValueError(f"personal view {len(h)} exceeds limit {self.max_prefix}; no crop")
        return h
    def is_eog(self,i):return i in self.eog
    def text(self,ids):
        return self.tok.decode(list(ids),skip_special_tokens=False,clean_up_tokenization_spaces=False)
    def answer_surface(self,ids,end):return _surface(ids,self.kind,self.text,end)
