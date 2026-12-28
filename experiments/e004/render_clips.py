"""Animate the free (CC0) VRoid characters in simple toon sets and render 33-frame training clips.
usage: python render_clips.py CHARACTER.vrm who OUTDIR [clip-id-filter]"""
import bpy,sys,math,shutil,os,json,struct,random,subprocess
from mathutils import Vector,Matrix,Quaternion
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from make_prompts import WHO,STYLE
from plan import PLAN
src,who,OUT=sys.argv[1:4]; ONLY=sys.argv[4].split(',') if len(sys.argv)>4 else None
os.makedirs(OUT,exist_ok=True); FPS,NF=16,33; X,Y,Z=Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1))
rad=math.radians; sin=math.sin; cos=math.cos; TAU=math.tau
def lin(c): return tuple((v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4) for v in c[:3])+(1,)
def node_shade(nt,lo):
    g=nt.nodes.new('ShaderNodeNewGeometry'); d=nt.nodes.new('ShaderNodeVectorMath'); d.operation='DOT_PRODUCT'; d.inputs[1].default_value=Vector((-.45,.6,.66)).normalized()
    r=nt.nodes.new('ShaderNodeMapRange'); r.inputs[1].default_value=.0; r.inputs[2].default_value=.12; r.inputs[3].default_value=lo; r.inputs[4].default_value=1
    nt.links.new(g.outputs['Normal'],d.inputs[0]); nt.links.new(d.outputs['Value'],r.inputs[0]); return r.outputs[0]
def toon(col,lo=.72):
    m=bpy.data.materials.new('set'); m.use_nodes=True; nt=m.node_tree; nt.nodes.clear(); o=nt.nodes.new('ShaderNodeOutputMaterial'); e=nt.nodes.new('ShaderNodeEmission')
    e.inputs[0].default_value=lin(col); nt.links.new(node_shade(nt,lo),e.inputs[1]); nt.links.new(e.outputs[0],o.inputs[0]); return m
# ---------- character
bpy.ops.wm.read_factory_settings(use_empty=True); S=bpy.context.scene
g=os.path.join(OUT,f'_{who}.glb'); shutil.copy(src,g); bpy.ops.import_scene.gltf(filepath=g); os.remove(g)
B=open(src,'rb').read(); J=json.loads(B[20:20+struct.unpack('<I',B[12:16])[0]]); V=J['extensions']['VRM']
tint={m['name']:m['vectorProperties'].get('_Color') for m in V['materialProperties']}
for m in list(bpy.data.materials):
    if not m.use_nodes: continue
    nt=m.node_tree; o=next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL'); t=next((n for n in nt.nodes if n.type=='TEX_IMAGE'),None)
    if not t: continue
    k=tint.get(m.name.split('.0')[0]) or (1,1,1,1); q=nt.nodes.new('ShaderNodeMixRGB'); q.blend_type='MULTIPLY'; q.inputs[0].default_value=1; q.inputs[2].default_value=lin(k)
    e=nt.nodes.new('ShaderNodeEmission'); tr=nt.nodes.new('ShaderNodeBsdfTransparent'); mx=nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(t.outputs['Color'],q.inputs[1]); nt.links.new(q.outputs[0],e.inputs[0]); nt.links.new(t.outputs['Alpha'],mx.inputs[0])
    if not any(s in m.name for s in('Face','Eye','Mouth','Brow')): nt.links.new(node_shade(nt,.84),e.inputs[1])
    nt.links.new(tr.outputs[0],mx.inputs[1]); nt.links.new(e.outputs[0],mx.inputs[2]); nt.links.new(mx.outputs[0],o.inputs['Surface'])
A=next(o for o in S.objects if o.type=='ARMATURE'); A.rotation_mode='XYZ'; PB=A.pose.bones
for b in PB: b.rotation_mode='QUATERNION'
REST={b.name:b.bone.matrix_local.to_3x3() for b in PB}
def bn(n): return PB['J_Bip_'+n]
def setrot(b,D): R=REST[b.name]; b.rotation_quaternion=(R.inverted()@D.to_3x3()@R).to_quaternion()
def Rm(ax,d): return Matrix.Rotation(rad(d),3,ax)
keys={}
for gr in V['blendShapeMaster']['blendShapeGroups']:
    for b in gr.get('binds',[]):
        mn=J['meshes'][b['mesh']]['name']
        for ob in S.objects:
            if ob.type=='MESH' and ob.data.name.split('.0')[0]==mn.split('.0')[0] and ob.data.shape_keys and len(ob.data.shape_keys.key_blocks)>b['index']+1:
                keys.setdefault(gr['name'],[]).append((ob.data.shape_keys.key_blocks[b['index']+1],b['weight']/100))
print(who,'faces',sorted(keys))
def face(**kw):
    for l in keys.values():
        for k,_ in l: k.value=0
    for n,v in kw.items():
        for k,w in keys.get(n,[]): k.value=min(1,k.value+v*w)
SEC=[b for b in PB if b.name.startswith('J_Sec') and any(s in b.name for s in('Hair','Skirt'))]
# ---------- moves: t in seconds -> pose dict (degrees)
def arm(p,s,down,swing=0,fwd=8,up=0):
    k=-1 if s=='L' else 1; p[f'{s}_UpperArm']=Rm(X,swing)@Rm(Y,k*down); p[f'{s}_LowerArm']=Rm(Z,k*fwd)@Rm(Y,-k*up)
def leg(p,s,a,knee=0,out=0):
    k=-1 if s=='L' else 1; p[f'{s}_UpperLeg']=Rm(X,a)@Rm(Y,-k*out); p[f'{s}_LowerLeg']=Rm(X,-knee); p[f'{s}_Foot']=Rm(X,(knee-a)*.7)
def base(t):
    p={}; arm(p,'L',72+1.5*sin(t*3)); arm(p,'R',72+1.5*sin(t*3)); leg(p,'L',0,0,1); leg(p,'R',0,0,1); p['C_Chest']=Rm(X,-1.2*sin(t*3)); p['C_Head']=Rm(Y,3*sin(t*1.7)); return p
def ease(a,b,t): u=min(1,max(0,(t-a)/(b-a))); return u*u*(3-2*u)
def move(name,t):
    p=base(t); root=dict(y=0,z=0,yaw=0); f=dict(Fun=.6)
    if name=='wave': arm(p,'R',-12,0,0,62+24*sin(TAU*1.9*t)); p['C_Head']=Rm(Y,7+3*sin(TAU*.9*t)); p['C_Spine']=Rm(Y,-3); f=dict(Joy=.9)
    elif name in('walk','run'):
        r=name=='run'; w=TAU*(1.55 if r else .95)*t; a=(38 if r else 24)
        for s,ph in(('L',0),('R',math.pi)): leg(p,s,a*sin(w+ph)+(8 if r else 2),(18 if r else 6)+(60 if r else 34)*max(0,cos(w+ph)),0); arm(p,s,70 if not r else 62,-(34 if r else 20)*sin(w+ph),62 if r else 14)
        p['C_Spine']=Rm(Z,5*sin(w))@Rm(X,-9 if r else -1); root['y']=(2.1 if r else .95)*t; f=dict(Joy=.7) if r else dict(Fun=.6)
    elif name=='jump':
        u=(t%1.03)/1.03; c=ease(0,.22,u)*(1-ease(.22,.34,u))+.8*ease(.76,.84,u)*(1-ease(.84,1,u)); h=max(0,1-((u-.54)/.24)**2)
        for s in 'LR': leg(p,s,38*c+16*h*(s=='L'),70*c+45*h*(s=='R')); arm(p,s,70-125*ease(.2,.42,u)*(1-ease(.7,.95,u)),-25*c,12)
        p['C_Spine']=Rm(X,-14*c); root['z']=.34*h; f=dict(Joy=1)
    elif name=='dance':
        w=TAU*1.0*t; k=sin(w)
        arm(p,'L',28-48*k,12,0,48); arm(p,'R',28+48*k,12,0,48); leg(p,'L',10*max(0,k),22*max(0,k)+6,5); leg(p,'R',10*max(0,-k),22*max(0,-k)+6,5)
        p['C_Hips']=Rm(Y,6*k)@Rm(Z,9*k); p['C_Spine']=Rm(Y,-9*k); p['C_Head']=Rm(Y,9*k); f=dict(Joy=.9)
    elif name=='spin': root['yaw']=360*ease(.1,1.9,t); arm(p,'L',22,0,6); arm(p,'R',22,0,6); leg(p,'R',12,30); f=dict(Joy=.8)
    elif name=='bow':
        b=ease(.15,.8,t)*(1-ease(1.35,1.95,t)); p['C_Spine']=Rm(X,-24*b); p['C_Chest']=Rm(X,-16*b); p['C_Head']=Rm(X,-14*b); arm(p,'L',66,26*b+4,38); arm(p,'R',66,26*b+4,38); f=dict(Fun=.7)
    elif name=='cheer': k=abs(sin(TAU*.95*t)); arm(p,'L',-38-14*k,0,0,30-22*k); arm(p,'R',-38-14*k,0,0,30-22*k); leg(p,'L',7*(1-k),14*(1-k)); leg(p,'R',7*(1-k),14*(1-k)); f=dict(Joy=1)
    elif name=='look': k=ease(.1,.6,t)-2*ease(.85,1.5,t); p['C_Neck']=Rm(Z,14*k); p['C_Head']=Rm(Z,22*k); p['C_Spine']=Rm(Z,6*k); f=dict(Surprised=.35)
    elif name=='point': k=ease(.15,.6,t); arm(p,'R',72-66*k,0,8-4*k,8*k+3*sin(5*t)*k); p['C_Head']=Rm(Z,-20*k); p['C_Spine']=Rm(Z,-7*k); f=dict(Joy=.6)
    elif name=='laugh': k=sin(TAU*2.6*t); p['C_Spine']=Rm(X,-5+2.5*k); p['C_Head']=Rm(X,7+2*k)@Rm(Y,5); arm(p,'R',58,38,112); f=dict(Joy=1,A=.35+.25*k)
    return p,root,f
# ---------- sets
SETS={}
def coll(n): c=bpy.data.collections.new(n); S.collection.children.link(c); SETS[n]=c; return c
def put(c,kind,loc,sc,col,rot=(0,0,0),lo=.72,**kw):
    getattr(bpy.ops.mesh,'primitive_'+kind+'_add')(location=loc,rotation=tuple(map(rad,rot)),**kw); o=bpy.context.object; o.scale=sc if isinstance(sc,tuple) else(sc,)*3
    k=(tuple(col),lo); M=put.m.setdefault(k,None) or toon(col,lo); put.m[k]=M; o.data.materials.append(M)
    for q in list(o.users_collection): q.objects.unlink(o)
    c.objects.link(o)
    if kind in('ico_sphere','uv_sphere','cylinder','cone'): o.data.polygons.foreach_set('use_smooth',[True]*len(o.data.polygons))
    return o
put.m={}; Rn=random.Random(4)
def cube(c,l,s,col,**k): return put(c,'cube',l,tuple(v/2 for v in s),col,**k)
def ball(c,l,s,col,**k): return put(c,'ico_sphere',l,s,col,subdivisions=3,**k)
def ground(c,col): cube(c,(0,0,-.05),(80,80,.1),col,lo=1)
def clouds(c):   # far behind the character; she faces +Y so the back is -Y
    for x in range(-14,15,5):
        z=3.4+Rn.random()*2; y=-26
        for d in(-1.3,0,1.2): ball(c,(x+d,y,z+(d==0)*.5),(1.4,.5,.9),(1,1,1),lo=.93)
def tree(c,x,y,s=1): put(c,'cylinder',(x,y,.8*s),(.16*s,.16*s,.8*s),(.5,.33,.2)); [ball(c,(x+a*s,y+b*s,(2+h)*s),r*s,(.36,.72,.33)) for a,b,h,r in((0,0,.4,.85),(-.55,.1,0,.65),(.55,-.1,.05,.68))]
def build():
    c=coll('park'); ground(c,(.55,.83,.42)); clouds(c); cube(c,(0,0,.003),(2.6,80,.004),(.93,.84,.66),lo=1)
    for x,y in((-3.2,-4),(3.4,-5),(-5.5,-8),(5.8,-9),(-2.6,-12),(2.9,-13),(-8.5,-5),(8.8,-6),(-3.6,3),(3.8,4)): tree(c,x,y,1+Rn.random()*.35)
    for i in range(9): ball(c,(-8+i*2+(.8 if i>3 else -.8),-6.5,.25),(.8,.5,.5),(.3,.63,.3))
    cube(c,(2,-1.6,.42),(1.3,.4,.07),(.72,.47,.27)); cube(c,(2,-1.8,.72),(1.3,.06,.35),(.72,.47,.27)); [cube(c,(2+d,-1.6,.2),(.07,.35,.4),(.35,.35,.4)) for d in(-.5,.5)]
    c=coll('beach'); ground(c,(.98,.9,.68)); clouds(c); cube(c,(0,-19,.01),(90,25,.06),(.25,.68,.86),lo=1); cube(c,(0,-6.4,.012),(90,.35,.07),(1,1,1),lo=1); cube(c,(0,-9.5,.012),(90,.12,.075),(.75,.93,.97),lo=1)
    for x,y in((-3.6,-4),(4.2,-5),(-6.8,-3)):
        for i in range(7): put(c,'cylinder',(x+.03*i*i*.4,y,.25+i*.42),(.14-.008*i,.14-.008*i,.24),(.62,.45,.28))
        for a in range(7): put(c,'uv_sphere',(x+.45+.75*cos(a*TAU/7),y+.75*sin(a*TAU/7),3.0),(.85,.17,.05),(.27,.66,.33),rot=(0,18,a*360/7))
    for i in range(12): ball(c,(-6+Rn.random()*12,-5+Rn.random()*3.5,.03),.05+Rn.random()*.06,(.95,.72,.65))
    c=coll('flower meadow'); ground(c,(.62,.86,.45)); clouds(c)
    for x,h in((-13,5),(-3,6.5),(8,5.5),(17,6)): ball(c,(x,-24,-1.5),(8,3,h),(.47,.75,.55))
    for i in range(420):
        x=-9+Rn.random()*18; y=-14+Rn.random()*15
        if abs(x)<.7 and y>-1.2: continue
        q=.05+.03*Rn.random(); put(c,'cylinder',(x,y,.1),(.012,.012,.1),(.3,.65,.3),vertices=5); ball2=put(c,'ico_sphere',(x,y,.22),(q,q,q*.6),Rn.choice([(1,.55,.7),(1,.85,.3),(1,1,1),(.72,.6,1)]),subdivisions=1)
    c=coll('cosy bedroom'); cube(c,(0,0,-.05),(9,9,.1),(.85,.66,.47),lo=1); cube(c,(0,-2.6,1.6),(9,.1,3.4),(1,.9,.82),lo=1); cube(c,(-3.4,0,1.6),(.1,9,3.4),(.96,.84,.77),lo=1); cube(c,(3.4,0,1.6),(.1,9,3.4),(.96,.84,.77),lo=1)
    put(c,'cylinder',(0,-.1,.006),(1.5,1.2,.006),(.98,.76,.8),lo=1,vertices=48); cube(c,(-2.1,-1.6,.25),(1.6,1.9,.5),(.97,.97,1)); cube(c,(-2.1,-1.3,.52),(1.62,1.4,.12),(.6,.75,.95)); cube(c,(-2.1,-2.3,.62),(1.1,.4,.2),(1,1,1)); cube(c,(-2.1,-2.5,.6),(1.7,.1,1.2),(.7,.48,.3))
    cube(c,(.35,-2.53,1.7),(1.3,.06,1.2),(1,1,1),lo=1); cube(c,(.35,-2.5,1.7),(1.16,.06,1.06),(.62,.86,1),lo=1); cube(c,(.35,-2.46,1.7),(.05,.05,1.1),(1,1,1),lo=1); [cube(c,(.35+d,-2.44,1.65),(.32,.06,1.5),(1,.72,.76)) for d in(-.82,.82)]
    cube(c,(2.3,-2.3,.95),(1.1,.4,1.9),(.72,.5,.32))
    for z in(.45,.95,1.45):
        cube(c,(2.3,-2.08,z),(1,.05,.38),(.45,.3,.2),lo=1); [cube(c,(1.9+i*.11,-2.04,z),(.08,.06,.2+.1*Rn.random()),Rn.choice([(.9,.4,.4),(.4,.6,.9),(.95,.8,.4),(.5,.8,.6)])) for i in range(8)]
    c=coll('classroom'); cube(c,(0,0,-.05),(12,12,.1),(.82,.68,.5),lo=1); cube(c,(0,-3.2,1.6),(12,.1,3.4),(.95,.94,.87),lo=1); cube(c,(-4.2,0,1.6),(.1,12,3.4),(.9,.9,.84),lo=1); cube(c,(4.2,0,1.6),(.1,12,3.4),(.9,.9,.84),lo=1)
    cube(c,(0,-3.13,1.6),(4.2,.08,1.35),(.65,.46,.3),lo=1); cube(c,(0,-3.09,1.6),(4,.08,1.2),(.18,.42,.34),lo=1); put(c,'cylinder',(3,-3.1,2.5),(.24,.24,.04),(1,1,1),rot=(90,0,0),lo=1)
    for x in(-2.7,-1.5,1.5,2.7):
        for y in(-1.7,-.3): cube(c,(x,y,.68),(.75,.5,.05),(.87,.67,.42)); [cube(c,(x+a,y+b,.33),(.04,.04,.66),(.5,.52,.58)) for a in(-.33,.33) for b in(-.2,.2)]
    c=coll('theatre stage'); cube(c,(0,0,-.05),(16,16,.1),(.6,.38,.24),lo=1)
    for i in range(34): put(c,'cylinder',(-6.6+i*.4,-2.6+(i%2)*.06,2),(.24,.14,2.2),(.78,.14,.2),lo=.62)
    cube(c,(0,-2.3,3.1),(16,.3,.7),(.9,.7,.3)); [ball(c,(-6+i*1,-1.9,.1),(.13,.13,.13),(1,.93,.6),lo=.95) for i in range(13)]; put(c,'cylinder',(0,0,.004),(1.5,1.5,.004),(.95,.76,.5),lo=1,vertices=64)
build()
SKY={'park':(.5,.8,.98),'beach':(.45,.78,.98),'flower meadow':(.6,.84,.98),'cosy bedroom':(1,.9,.82),'classroom':(.95,.94,.87),'theatre stage':(.2,.08,.12)}
W=bpy.data.worlds.new('w'); S.world=W; W.use_nodes=True; bg=next(n for n in W.node_tree.nodes if n.type=='BACKGROUND')
cam=bpy.data.cameras.new('c'); C=bpy.data.objects.new('c',cam); S.collection.objects.link(C); S.camera=C; cam.lens=50
R=S.render; R.engine='CYCLES'; S.cycles.samples=24; S.cycles.transparent_max_bounces=32; S.cycles.max_bounces=0; S.cycles.use_denoising=False; S.cycles.device='GPU'; R.use_persistent_data=True
P=bpy.context.preferences.addons['cycles'].preferences; P.compute_device_type='CUDA'; P.get_devices()
for d in P.devices: d.use=d.type=='CUDA'
S.view_settings.view_transform='Standard'; R.resolution_x,R.resolution_y=640,368; R.image_settings.file_format='PNG'
upd=bpy.context.view_layer.update
def world(b,tail=False): return A.matrix_world@(b.tail if tail else b.head)
for b in PB: b.rotation_quaternion=(1,0,0,0)
upd(); HEAD=world(bn('C_Head')).z+.1; feet=[b for b in PB if 'ToeBase' in b.name or 'Foot' in b.name]; SOLE=min(world(b,True).z for b in feet)
SHOT={'full':(4.7,.5),'medium':(2.5,.74),'close':(1.45,.93),'side':(4.3,.5),'high':(4.5,.5)}
def pose(mv,t):
    p,r,f=move(mv,t)
    for b in PB: b.rotation_quaternion=(1,0,0,0)
    for n,D in p.items(): setrot(bn(n),D)
    for b in SEC:      # skirt follows the legs so they do not poke through
        if 'Skirt' in b.name and b.parent and not b.parent.name.startswith('J_Sec'):
            s='L' if '_L_' in b.name else 'R'; a=p[f'{s}_UpperLeg'].to_euler().x; back='Back' in b.name
            setrot(b,Matrix.Rotation((min(0,a) if back else max(0,a))*.75,3,X))
    A.rotation_euler=(0,0,rad(r['yaw'])+YAW); A.location=(0,0,0); upd()
    z=SOLE-min(world(b,True).z for b in feet); d=Matrix.Rotation(YAW,3,'Z')@Vector((0,r['y'],0)); A.location=(d.x,d.y,z+r['z']); upd(); return p,r,f
for cid,(w,mv,place,shot,yaw) in PLAN.items():
    if w!=who or (ONLY and cid not in ONLY) or os.path.exists(f'{OUT}/{cid}.mp4'): continue
    for n,c in SETS.items(): c.hide_render=n!=place
    bg.inputs[0].default_value=lin(SKY[place]); YAW=rad(yaw); state={}; fd=f'{OUT}/{cid}'; os.makedirs(fd,exist_ok=True); prev={}; pv={}; rng=random.Random(cid); blink=.4+rng.random()*1.1; drift=rng.choice([-1,1])
    dist,hz=SHOT[shot]
    for fr in range(-10,NF):
        t=max(0,fr)/FPS; tt=t if mv not in('walk','run','dance') else fr/FPS+10/FPS
        p,r,f=pose(mv,tt)
        for b in SEC:  # hair and skirt lag behind the motion: one damped spring per bone
            x=world(b,True); v=(x-prev.get(b.name,x))*FPS; acc=(v-pv.get(b.name,v))*FPS; prev[b.name]=x; pv[b.name]=v; q,qv=state.get(b.name,(Vector(),Vector()))
            for _ in range(4): qv=qv+(-acc*.55-v*1.6-q*95-qv*9)*(1/FPS/4); q=q+qv*(1/FPS/4)
            if q.length>.5: q=q.normalized()*.5
            state[b.name]=(q,qv)
        if fr<0: continue
        inv=A.matrix_world.to_3x3().inverted()
        for b in SEC:
            q=inv@state[b.name][0]*(.45 if 'Skirt' in b.name else 1); q=q+Vector((.012*sin(3*t+b.head.x*9),0,0)); down=Vector((0,0,-1)); D=down.rotation_difference(down+Vector((q.x,q.y,min(.02 if 'Skirt' in b.name else .3,q.z)))).to_matrix()
            Rr=REST[b.name]; b.rotation_quaternion=(Rr.inverted()@D@Rr).to_quaternion()@b.rotation_quaternion
        bl=max(0,1-abs(t-blink)/.09); f['Blink']=0 if f.get('Joy',0)>.95 else bl; face(**f); upd()
        ctr=Vector((A.location.x,A.location.y,0)); u=fr/NF; ang=drift*rad(5)*(u-.5)+(rad(90)*drift if shot=='side' else 0); dd=dist*(1-.05*u)
        look=ctr+Vector((0,0,HEAD*hz+(.12 if shot=='full' else 0))); pos=ctr+Vector((sin(ang)*dd,cos(ang)*dd,look.z+(.95 if shot=='high' else .08)))
        if place in('cosy bedroom','classroom') and shot=='side': pos.x=max(-3.2,min(3.2,pos.x))
        C.location=pos; C.rotation_euler=(look-pos).to_track_quat('-Z','Y').to_euler(); R.filepath=os.path.abspath(f'{fd}/{fr:03d}.png'); bpy.ops.render.render(write_still=True)
    subprocess.run(['ffmpeg','-v','error','-y','-framerate',str(FPS),'-i',f'{fd}/%03d.png','-c:v','libx264','-crf','8','-pix_fmt','yuv420p',f'{OUT}/{cid}.mp4'],check=True); shutil.rmtree(fd); print('clip',cid,mv,place,shot,flush=True)
