"""Make one clip per test prompt, with or without the LoRA. Same seed and settings both times."""
import argparse,time,json,torch
from pathlib import Path
from diffusers import WanPipeline,WanTransformer3DModel,AutoencoderKLWan,UniPCMultistepScheduler
from diffusers.utils import export_to_video
p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--emb',required=True); p.add_argument('--out',required=True)
p.add_argument('--lora'); p.add_argument('--only',default='')
for a,d in dict(cap=7.4,frames=33,steps=30,w=640,h=368,cfg=6.0,shift=8.0,seed=0,scale=1.0).items(): p.add_argument('--'+a,type=type(d),default=d)
a=p.parse_args(); G=2**30; T=torch.bfloat16; out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
torch.cuda.set_per_process_memory_fraction(a.cap*G/torch.cuda.mem_get_info()[1])
e=torch.load(a.emb); keys=[k for k in e if k!='neg' and a.only in k]
tr=WanTransformer3DModel.from_pretrained(a.model,subfolder='transformer',torch_dtype=T,device_map='cuda')
vae=AutoencoderKLWan.from_pretrained(a.model,subfolder='vae',torch_dtype=torch.float32)
pipe=WanPipeline(tokenizer=None,text_encoder=None,vae=vae,transformer=tr,scheduler=UniPCMultistepScheduler.from_pretrained(a.model,subfolder='scheduler',flow_shift=a.shift))
if a.lora: pipe.load_lora_weights(a.lora,adapter_name='x'); pipe.set_adapters('x',a.scale); print('lora layers',sum('lora_A' in n for n,_ in tr.named_parameters()))
pipe.set_progress_bar_config(disable=True); L={}
for k in keys:
    if (out/f'{k}.pt').exists(): L[k]=torch.load(out/f'{k}.pt'); continue
    t=time.time(); L[k]=pipe(prompt_embeds=e[k][None].cuda(),negative_prompt_embeds=e['neg'][None].cuda(),height=a.h,width=a.w,num_frames=a.frames,num_inference_steps=a.steps,guidance_scale=a.cfg,generator=torch.Generator('cpu').manual_seed(a.seed),output_type='latent').frames.cpu()
    torch.save(L[k],out/f'{k}.pt'); print(k,f'{time.time()-t:.0f}s',flush=True)
print(f'peak {torch.cuda.max_memory_allocated()/G:.2f} GiB'); pipe.transformer=None; del tr; torch.cuda.empty_cache(); vae.cuda().enable_tiling()
mean=torch.tensor(vae.config.latents_mean).view(1,-1,1,1,1).cuda(); std=torch.tensor(vae.config.latents_std).view(1,-1,1,1,1).cuda()
for k,l in L.items():
    with torch.no_grad(): v=vae.decode(l.float().cuda()*std+mean).sample
    export_to_video(list(((v[0].permute(1,2,3,0).clamp(-1,1)+1)/2).cpu().numpy()),str(out/f'{k}.mp4'),fps=16)
print('done',len(L))
