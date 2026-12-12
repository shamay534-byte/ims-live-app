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
# ---- snowy backdrop behind archive clips: blurred snow photo, slow drift, falling flakes ----
import random
from PIL import ImageFilter,ImageDraw,ImageEnhance
_bg=ImageOps.exif_transpose(Image.open('photos/p11.jpg')).convert('RGB')
_s=max(W/_bg.width,H/_bg.height)*1.25
_bg=_bg.resize((round(_bg.width*_s),round(_bg.height*_s)),Image.LANCZOS).filter(ImageFilter.GaussianBlur(10))
_bg=ImageEnhance.Brightness(ImageEnhance.Color(_bg).enhance(0.75)).enhance(0.62)
_rng=random.Random(7)
FLAKES=[(_rng.uniform(0,W),_rng.uniform(0,H+40),_rng.choice([(2,60,150),(3,80,170),(4,110,190),(6,150,140),(9,200,70)]),_rng.uniform(0,6.28),_rng.uniform(.4,1.2)) for _ in range(260)]
def snow_bg(t):
    iw,ih=_bg.size;u=t/max(D,1)
    x0=(iw-W)*(0.15+0.7*u);y0=(ih-H)/2
    im=_bg.crop((round(x0),round(y0),round(x0)+W,round(y0)+H)).convert('RGBA')
    lay=Image.new('RGBA',(W,H),(0,0,0,0));dr=ImageDraw.Draw(lay)
    for x,y,(r,v,a),ph,sw in FLAKES:
        yy=(y+v*t)%(H+40)-20;xx=(x+28*sw*math.sin(t*0.9*sw+ph)+12*t)%W
        dr.ellipse((xx-r,yy-r,xx+r,yy+r),fill=(255,255,255,a))
    lay=lay.filter(ImageFilter.GaussianBlur(1.2))
    im.alpha_composite(lay);return im.convert('RGB')
ARCH=('seq/c_','seq/n10_','seq/b_')
_wm=Image.new('L',(W,H),0);ImageDraw.Draw(_wm).rectangle((26,612,96,682),fill=255);ImageDraw.Draw(_wm).rectangle((26,682,88,708),fill=255)
_wm=_wm.filter(ImageFilter.GaussianBlur(5))
def unmark(fr):  # blur the capture-site TV icon / watermark left of the Channel 10 logo
    return Image.composite(fr.filter(ImageFilter.GaussianBlur(16)),fr,_wm)
def render(sh,t):
    if 'seq' in sh:
        fr=render_seq(sh,t)
        if sh['seq'].startswith(ARCH):
            fr=unmark(fr)
            bg=snow_bg(t);bg.paste(fr.crop((0,610,W,1420)),(0,610));return bg
        return fr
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
