# Renders the photo layer: smooth sub-pixel Ken Burns + crossfades, raw RGB to stdout.
import json,sys,math
from PIL import Image,ImageOps
W,H,FPS,XF=1080,1920,30,0.5
tl=json.load(open('timeline.json'))
shots=tl['shots'];D=tl['duration']
cache={}
def img(p):
    if p not in cache:
        im=ImageOps.exif_transpose(Image.open(p)).convert('RGB')
        s=max(W/im.width,H/im.height)*1.18
        cache[p]=im.resize((round(im.width*s),round(im.height*s)),Image.LANCZOS)
        if len(cache)>4: cache.pop(next(iter(cache)))
    return cache[p]
def ease(u): return 0.5-0.5*math.cos(math.pi*min(max(u,0),1))
import os,glob
seqcache={}
def render_seq(sh,t):
    fs=seqcache.setdefault(sh['seq'],sorted(glob.glob(os.path.join(sh['seq'],'*.jpg'))))
    i=min(len(fs)-1,max(0,int((t-sh['start']+sh.get('offset',0))*FPS)))
    im=Image.open(fs[i]).convert('RGB')
    return im if im.size==(W,H) else ImageOps.fit(im,(W,H))
def render(sh,t):
    if 'seq' in sh: return render_seq(sh,t)
    im=img(sh['photo']);iw,ih=im.size
    u=(t-sh['start'])/(sh['end']-sh['start']+XF)
    base=max(W/iw,H/ih)            # scale (output px per source px) that just covers
    mo=sh['motion'];z0,z1=1.0,1.0
    if mo=='in': z0,z1=1.02,1.14
    elif mo=='out': z0,z1=1.14,1.02
    else: z0=z1=1.06
    z=z0+(z1-z0)*ease(u) if mo in('in','out') else z0
    sc=base*z; vw,vh=W/sc,H/sc      # visible source region
    mx,my=(iw-vw)/2,(ih-vh)/2
    cx,cy=iw/2,ih/2
    e=ease(u)*2-1
    if mo=='left': cx=iw/2+mx*0.9*-e
    if mo=='right': cx=iw/2+mx*0.9*e
    if mo=='up': cy=ih/2+my*0.9*-e
    x0,y0=cx-vw/2,cy-vh/2
    return im.transform((W,H),Image.AFFINE,(1/sc,0,x0,0,1/sc,y0),resample=Image.BICUBIC)
out=sys.stdout.buffer
for f in range(int(D*FPS)):
    t=f/FPS
    act=[s for s in shots if s['start']<=t<s['end']+XF]
    if not act: act=[shots[-1]]
    if len(act)>1 and act[1].get('hard'): act=[act[1]]
    fr=render(act[0],t)
    if len(act)>1:
        a=(t-act[1]['start'])/XF
        fr=Image.blend(fr,render(act[1],t),max(0,min(1,a)))
    out.write(fr.tobytes())
