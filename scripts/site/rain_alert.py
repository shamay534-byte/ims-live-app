"""Rain-approach alerts from the IMS radar: clean the scan, track the rain, say when it reaches a point.

A scan is a 470x470 uint8 level map (0 = nothing, 15 = 0.1 mm/h, then 15 per colour-bar step), 1.22 km a pixel.
clean()    removes interference and says why each echo was dropped
motion()   rain movement, pixels per 5 min, from the last scans
outlook()  chance of rain at each point for 0..90 min ahead
Tracker    turns that into alerts: confirmed twice, one per event, only when it is dry now
"""
import numpy as np,cv2
KM=1.22;N=470;WET=30 # 0.2 mm/h
MARK=[.1,.2,.7,1.2,2,4,6,9,13,18,24,30,40,50,100,200]
def mmh(l):return float(np.interp(l/15-1,range(16),MARK)) if l>0 else 0.
_m=lambda a:np.arcsinh(np.tan(np.radians(a)))
BN,BE,BS,BW=34.5318966,37.8648132,29.4468657,31.7662932
def px(lon,lat):return ((lon-BW)/(BE-BW)*N,(_m(BN)-_m(lat))/(_m(BN)-_m(BS))*N)
RX,RY=px(34.81,32.0)
yy,xx=np.mgrid[0:N,0:N].astype('f4');RR=np.hypot(xx-RX,yy-RY);AZ=np.arctan2(yy-RY,xx-RX)
NA,NR=1440,240
def _polar(a):return cv2.warpPolar(a,(NR,NA),(RX,RY),NR,cv2.INTER_NEAREST|cv2.WARP_POLAR_LINEAR)
_mx=np.clip(RR,0,NR-1).astype('f4');_my=((AZ%(2*np.pi))/(2*np.pi)*NA).astype('f4')
def _comp(b):
    n,l,s,_=cv2.connectedComponentsWithStats(b.astype('u1'),connectivity=8);return n,l,s
def clean(cur,prev=(),clim=None):
    """-> (clean scan, why) ; why: 1 spoke, 2 speck, 3 seen in this scan only, 4 known ground clutter"""
    why=np.zeros((N,N),'u1');b=cur>0
    if clim is not None:why[b&(clim>.02)]=4
    # spokes: narrow in angle, long along the beam. Rain is wide in both.
    p=_polar(b.astype('u1'));pad=np.vstack([p[-60:],p,p[:60]])
    wide=np.zeros_like(pad)
    for r0,r1 in((0,30),(30,60),(60,110),(110,170),(170,240)): # ~5 px wide at each range, at least 3.5 degrees
        k=int(np.clip(5.2/((r0+r1)/2)/(2*np.pi)*NA,14,60))|1;e0,e1=max(0,r0-2),min(NR,r1+2)
        wide[:,r0:r1]=cv2.morphologyEx(pad[:,e0:e1],cv2.MORPH_OPEN,np.ones((k,1),'u1'))[:,r0-e0:r1-e0]
    th=((pad>0)&(wide==0)).astype('u1');ln=cv2.morphologyEx(cv2.morphologyEx(th,cv2.MORPH_CLOSE,np.ones((1,9),'u1')),cv2.MORPH_OPEN,np.ones((1,18),'u1'))
    sp=cv2.remap((cv2.dilate(ln,np.ones((3,1),'u1'))&th)[60:-60],_mx,_my,cv2.INTER_NEAREST);why[b&(sp>0)&(why==0)]=1
    c=b&(why==0);n,l,s=_comp(c);small=s[:,4]<9;small[0]=False;why[small[l]&c]=2
    if len(prev): # real rain was somewhere near in one of the last two scans
        near=np.zeros((N,N),'u1')
        for q in prev[-2:]:near|=(q>0).astype('u1')
        near=cv2.dilate(near,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)));c=b&(why==0);n,l,s=_comp(c)
        hit=np.bincount(l[c&(near>0)],minlength=n);gone=(hit<.25*s[:,4]);gone[0]=False;why[gone[l]&c]=3
    return np.where(why==0,cur,0).astype('u1'),why
_dis=None
def motion(fr):
    """fr: clean scans, oldest first. -> flow (h,w,2) px per scan, and how steady it is (0..1)"""
    global _dis
    if _dis is None:_dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g=[cv2.GaussianBlur(np.minimum(f,150).astype('f4')*1.6,(0,0),2.2).astype('u1') for f in fr];num=np.zeros((N,N,2),'f4');den=np.full((N,N),1e-6,'f4');ms=[]
    st=2 if len(g)>4 else 1
    for i in range(len(g)-st):
        a,b=g[i],g[i+st];w=(np.minimum(a,b)>8).astype('f4')
        if w.sum()<30:continue
        f=_dis.calc(a,b,None)/st;ok=(np.hypot(f[...,0],f[...,1])<9);w*=ok
        num+=f*w[...,None];den+=w;ms.append((f*w[...,None]).sum((0,1))/max(1,w.sum()))
    if not ms:return np.zeros((N,N,2),'f4'),0.
    mean=(num.sum((0,1))/den.sum()).astype('f4');k=(0,0),22;B=cv2.GaussianBlur
    sm=(np.dstack([B(num[...,j],*k) for j in(0,1)])+mean*.05)/(B(den,*k)+.05)[...,None]
    ms=np.array(ms);return sm,float(np.clip(1-ms.std(0).max()/(np.hypot(*mean)+1.2),0,1))
def _disk(r):
    k=int(np.ceil(r));y,x=np.mgrid[-k:k+1,-k:k+1];d=(np.hypot(x,y)<=r+.3).astype('f4');return d/d.sum()
def outlook(cur,flow,pts,ahead=90,step=5):
    """-> prob[len(pts), T], level[len(pts), T] for 0, 5 .. ahead minutes"""
    wet=(cur>=WET).astype('f4');P=[];L=[];p0=np.array(pts,'f4');p=p0.copy()
    for t in range(0,ahead+1,step):
        if t: # walk back along the flow
            f=cv2.remap(flow,p[:,:1],p[:,1:],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(-1,2);p=p-f*(step/5)
        k=_disk(1.7+t*.045);a=cv2.filter2D(wet,-1,k);v=cv2.filter2D(cur.astype('f4'),-1,k)
        s=lambda m:cv2.remap(m,p[:,:1],p[:,1:],cv2.INTER_LINEAR,borderValue=0).ravel()
        q=s(a);P.append(q);L.append(np.where(q>.02,s(v)/np.maximum(q,.02),0))
    return np.array(P).T,np.minimum(np.array(L).T,255)
class Tracker:
    """state for one place: feed(prob, level, steady) once a scan -> alert dict or None"""
    def __init__(s,lead,p=.42,again=45):s.lead,s.p,s.again=lead,p,again;s.streak=0;s.quiet=999;s.open=False
    def feed(s,P,L,steady):
        s.quiet+=5;now=P[0]>=.35
        if now:s.open=True;s.quiet=0;s.streak=0;return None
        if s.open and s.quiet>=s.again:s.open=False
        n=s.lead//5+1;hit=np.where(P[1:n]>=s.p)[0]
        s.streak=s.streak+1 if len(hit) else 0
        if s.open or s.streak<2:return None
        i=int(hit[0])+1;s.open=True;s.quiet=0
        return {'eta':i*5,'mmh':round(mmh(L[i:i+4].max()),1),'p':round(float(P[1:n].max()),2)}
