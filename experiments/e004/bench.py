"""Score character match and scene match. Rules fixed before any clip was scored.

python bench.py match OUT.json base=DIR0,DIR1,DIR2 ours=DIR0,DIR1,DIR2   # env with dghs-imgutils, CPU
python bench.py scene OUT.json base=DIR0,DIR1,DIR2 ours=DIR0,DIR1,DIR2   # env with torch and transformers

match: find the person in frames 8, 16 and 24 of each clip, then compare people with CCIP, a model that
       tells whether two anime pictures show the same character. Main number: of all pairs of clips of the
       same character in DIFFERENT scenes, the share CCIP calls the same character at its default threshold.
       Checks: Bibi against Rubi should score low, and frames inside one clip should score high.
scene: CLIP compares each frame with short descriptions of all 8 scenes, with no character details.
       Main number: the share of clips whose own scene scores highest, out of 8."""
import sys,json,subprocess,itertools,numpy as np
from pathlib import Path
W,H,FR=640,368,(8,16,24)
SCENES={'1-bibi-seen':'an anime girl waves hello in a sunny park','2-bibi-seen':'an anime girl jumps with joy on a beach',
'3-bibi-new':'an anime girl walks through a green rice field at sunrise','4-bibi-new':'an anime girl holds a red umbrella in the rain on a city street',
'5-rubi-seen':'an anime girl dances in a cosy bedroom','6-rubi-seen':'an anime girl walks through a sunny park',
'7-rubi-new':'an anime girl stands in falling snow in front of a small wooden cabin','8-rubi-new':'an anime girl eats an ice cream cone at a night market with glowing lanterns'}
def frames(f):
    raw=subprocess.run(['ffmpeg','-v','error','-i',str(f),'-f','rawvideo','-pix_fmt','rgb24','-'],capture_output=True,check=True).stdout
    v=np.frombuffer(raw,np.uint8).reshape(-1,H,W,3); assert len(v)==33,(f,v.shape); from PIL import Image
    return [Image.fromarray(v[i]) for i in FR]
mode,out=sys.argv[1:3]; runs={k:v.split(',') for k,v in (a.split('=') for a in sys.argv[3:])}; R={}
if mode=='match':
    from imgutils.detect import detect_person
    from imgutils.metrics import ccip_extract_feature,ccip_batch_differences,ccip_default_threshold
    T=ccip_default_threshold(); R['threshold']=T
    for name,dirs in runs.items():
        feats=[]; ids=[]; missed=0
        for s,d in enumerate(dirs):
            for k in SCENES:
                for im in frames(Path(d)/f'{k}.mp4'):
                    b=detect_person(im)
                    if b: im=im.crop(max(b,key=lambda x:(x[0][2]-x[0][0])*(x[0][3]-x[0][1]))[0])
                    else: missed+=1
                    feats.append(ccip_extract_feature(im)); ids.append((s,k))
        D=ccip_batch_differences(feats); clips=[(s,k) for s in range(len(dirs)) for k in SCENES]; n=len(FR)
        C=lambda i,j:float(D[i*n:i*n+n,j*n:j*n+n].mean())
        who=lambda c:c[1].split('-')[1]; P={'bibi':[],'rubi':[],'cross':[],'same_scene':[]}; pairs=[]
        for i,j in itertools.combinations(range(len(clips)),2):
            g='cross' if who(clips[i])!=who(clips[j]) else 'same_scene' if clips[i][1]==clips[j][1] else who(clips[i])
            P[g].append(C(i,j)); pairs.append((clips[i],clips[j],g,round(P[g][-1],4)))
        inside=[float(D[i*n+a,i*n+b]) for i in range(len(clips)) for a,b in itertools.combinations(range(n),2)]
        P['main']=P['bibi']+P['rubi']; P['inside_clip']=inside
        R[name]={g:dict(pairs=len(v),same=round(float(np.mean(np.array(v)<=T)),4),mean_difference=round(float(np.mean(v)),4)) for g,v in P.items()}
        R[name]['no_person_found_frames']=missed; R[name]['all_pairs']=pairs
        print(name,{g:v for g,v in R[name].items() if g!='all_pairs'},flush=True)
else:
    import torch; from transformers import CLIPModel,CLIPProcessor
    M='openai/clip-vit-large-patch14'; m=CLIPModel.from_pretrained(M,dtype=torch.float16,device_map='cuda').eval(); p=CLIPProcessor.from_pretrained(M); keys=list(SCENES)
    for name,dirs in runs.items():
        top=[]; sc=[]; rows=[]
        for s,d in enumerate(dirs):
            for i,k in enumerate(keys):
                x=p(text=list(SCENES.values()),images=frames(Path(d)/f'{k}.mp4'),return_tensors='pt',padding=True).to('cuda'); x['pixel_values']=x['pixel_values'].half()
                with torch.no_grad(): l=(m(**x).logits_per_image/m.logit_scale.exp()).float().mean(0).cpu().numpy()
                top.append(int(l.argmax())==i); sc.append(float(l[i])); rows.append((s,k,keys[int(l.argmax())],round(sc[-1],4)))
        R[name]=dict(clips=len(top),own_scene_first=int(sum(top)),mean_similarity=round(float(np.mean(sc)),4),rows=rows); print(name,{k:v for k,v in R[name].items() if k!='rows'},flush=True)
json.dump(R,open(out,'w'),indent=1)
