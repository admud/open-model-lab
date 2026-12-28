"""LoRA training for Wan2.1 T2V 1.3B on a 10 GB card. Clips and captions are encoded once, first."""
import argparse,json,time,random,torch,subprocess,numpy as np
from pathlib import Path
from diffusers import WanTransformer3DModel,AutoencoderKLWan,WanPipeline
from peft import LoraConfig,get_peft_model_state_dict,set_peft_model_state_dict
p=argparse.ArgumentParser()
for k in('model','clips','emb','out'): p.add_argument('--'+k,required=True)
for a,d in dict(steps=2000,rank=16,lr=1e-4,warmup=50,drop=.08,shift=3.0,seed=0,save=100,rest=.5,cap=7.4,w=640,h=368,frames=33).items(): p.add_argument('--'+a,type=type(d),default=d)
a=p.parse_args(); G=2**30; T=torch.bfloat16; out=Path(a.out); out.mkdir(parents=True,exist_ok=True); D='cuda'
torch.cuda.set_per_process_memory_fraction(a.cap*G/torch.cuda.mem_get_info()[1]); torch.manual_seed(a.seed)
emb=torch.load(a.emb); names=sorted(k for k in emb if k not in('neg','empty')); cache=out/'latents.pt'
if cache.exists(): lat=torch.load(cache)
else:
    vae=AutoencoderKLWan.from_pretrained(a.model,subfolder='vae',torch_dtype=torch.float32).to(D); vae.enable_tiling(); lat={}
    mean=torch.tensor(vae.config.latents_mean).view(1,-1,1,1,1).to(D); std=torch.tensor(vae.config.latents_std).view(1,-1,1,1,1).to(D)
    for n in names:
        raw=subprocess.run(['ffmpeg','-v','error','-i',f'{a.clips}/{n}.mp4','-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
        v=np.frombuffer(raw,np.uint8).reshape(-1,a.h,a.w,3); assert len(v)==a.frames,(n,v.shape)
        x=torch.from_numpy(v.copy()).to(D).float().permute(3,0,1,2)[None]/127.5-1
        with torch.no_grad(): lat[n]=((vae.encode(x).latent_dist.mode()-mean)/std).cpu()
    torch.save(lat,cache); del vae; torch.cuda.empty_cache()
z=torch.stack([v for v in lat.values()]); print(len(names),'clips',tuple(z.shape[2:]),f'latent mean {z.mean():.2f} std {z.std():.2f}',flush=True)
m=WanTransformer3DModel.from_pretrained(a.model,subfolder='transformer',torch_dtype=T,device_map=D); m.requires_grad_(False)
m.add_adapter(LoraConfig(r=a.rank,lora_alpha=a.rank,init_lora_weights='gaussian',target_modules=['to_q','to_k','to_v','to_out.0','ffn.net.0.proj','ffn.net.2']))
P=[q for q in m.parameters() if q.requires_grad]
for q in P: q.data=q.data.float()
m.enable_gradient_checkpointing(); m.train(); opt=torch.optim.AdamW(P,lr=a.lr,weight_decay=.01); start=0; st=out/'state.pt'
if st.exists():
    s=torch.load(st,map_location='cpu'); set_peft_model_state_dict(m,s['lora']); opt.load_state_dict(s['opt']); start=s['step']; print('resumed at',start); del s
order=[]; r=random.Random(a.seed)
while len(order)<a.steps: b=names[:]; r.shuffle(b); order+=b
t0=time.time(); run=[]
for i in range(start,a.steps):
    g=torch.Generator(D).manual_seed(a.seed*10**6+i); n=order[i]; x=lat[n].to(D); e=emb['empty' if random.Random(i).random()<a.drop else n][None].to(D)
    for q in opt.param_groups: q['lr']=a.lr*min(1,(i+1)/a.warmup)
    noise=torch.randn(x.shape,generator=g,device=D); u=torch.sigmoid(torch.randn(1,generator=g,device=D)); s=a.shift*u/(1+(a.shift-1)*u)
    with torch.autocast(D,T): o=m(hidden_states=((1-s)*x+s*noise).to(T),timestep=s*1000,encoder_hidden_states=e,return_dict=False)[0]
    loss=torch.nn.functional.mse_loss(o.float(),noise-x)
    if not loss.isfinite(): raise SystemExit(f'loss not finite at step {i}')
    loss.backward(); torch.nn.utils.clip_grad_norm_(P,1.); opt.step(); opt.zero_grad(set_to_none=True); run.append(loss.item()); k=i+1
    time.sleep(a.rest)   # keeps a hot card a few degrees cooler
    if k%50==0 or k==start+3: print(f'step {k} loss {np.mean(run[-50:]):.4f} {(time.time()-t0)/(k-start):.2f}s/step peak {torch.cuda.max_memory_allocated()/G:.2f} GiB',flush=True)
    if k%a.save==0 or k==a.steps:
        sd={q:v.detach().cpu() for q,v in get_peft_model_state_dict(m).items()}
        WanPipeline.save_lora_weights(str(out/f'step{k}'),transformer_lora_layers={q:v.to(T).contiguous() for q,v in sd.items()}); torch.save({'lora':sd,'opt':opt.state_dict(),'step':k},str(st)+'.tmp'); Path(str(st)+'.tmp').replace(st)
print('done',flush=True)
