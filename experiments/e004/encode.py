"""Encode prompts with the 23 GB UMT5 encoder, one block on the GPU at a time."""
import json,sys,time,resource,torch
from pathlib import Path
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device as put
from safetensors import safe_open
from transformers import AutoTokenizer,AutoConfig,UMT5EncoderModel
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
M=Path(sys.argv[1]); prompts=json.load(open(sys.argv[2])); out=sys.argv[3]
t=time.time(); te=M/'text_encoder'
wm=json.load(open(te/'model.safetensors.index.json'))['weight_map']
tok=AutoTokenizer.from_pretrained(M/'tokenizer')
with init_empty_weights(): m=UMT5EncoderModel(AutoConfig.from_pretrained(te))
m.eval(); enc=m.encoder; D='cuda'; T=torch.bfloat16
def load(name): 
    with safe_open(te/wm[name],'pt') as f: return f.get_tensor(name)
def fill(mod,prefix):
    for n,_ in mod.named_parameters(): put(mod,n,D,value=load(prefix+n),dtype=T)
def pre(prefix): return lambda mod,a: fill(mod,prefix)
def post(mod,a,o): mod.to('meta')
for i,b in enumerate(enc.block):
    b.register_forward_pre_hook(pre(f'encoder.block.{i}.')); b.register_forward_hook(post)
fill(enc.final_layer_norm,'encoder.final_layer_norm.')
b=tok([prompt_clean(p) for p in prompts.values()],padding='longest',max_length=512,truncation=True,return_tensors='pt',add_special_tokens=True)
ids,mask=b.input_ids,b.attention_mask
with safe_open(te/wm['shared.weight'],'pt') as f:
    s=f.get_slice('shared.weight'); rows={i:s[i:i+1][0].to(T) for i in ids.unique().tolist()}
emb=torch.stack([torch.stack([rows[i] for i in r]) for r in ids.tolist()]).to(D)
with torch.no_grad(): h=enc(inputs_embeds=emb,attention_mask=mask.to(D)).last_hidden_state
res={}
for k,v,a in zip(prompts,h,mask):
    n=int(a.sum()); z=torch.zeros(512,v.shape[-1],dtype=T); z[:n]=v[:n].cpu(); assert z.isfinite().all(); res[k]=z
torch.save(res,out)
print(f'{len(res)} prompts {time.time()-t:.0f}s  std {h.float().std():.3f}  gpu {torch.cuda.max_memory_allocated()/2**30:.2f} GiB')
