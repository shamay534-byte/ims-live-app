"""Every model map of the site, packed small: ICON-IL, COSMO-IL (every hour, 90 h) and ECMWF (3-hourly for 3 days, then 6-hourly to day 15)."""
import json,numpy as np,os,sys
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
from scipy.ndimage import gaussian_filter as gf,minimum_filter,maximum_filter
SRC='public/data';OUT='public/tal';LV=['925','850','700','500','300','250']
DIR={'i':'ims-icon','c':'ims-cosmo','e':'ecmwf'}
def man(k):
    # newest finished run; a run still being written is taken only if there is no other
    d=f'{SRC}/{DIR[k]}';m=json.load(open(d+'/manifest.json'))
    if m.get('complete',True):return m
    for r in sorted((r for r in os.listdir(d) if r.isdigit()),reverse=True):
        q=json.load(open(f'{d}/{r}/manifest.json'))
        if q.get('complete',True):return q
    return m
MAN={k:man(k) for k in DIR}
ims=list(range(91));HRS={'i':ims,'c':ims,'e':list(range(0,73,3))+list(range(78,361,6))};HRS={k:[h for h in v if h in MAN[k]['steps']] for k,v in HRS.items()}
def raw(p,n):
    m=MAN[p];g=m['grid'];f=m['fields'][n];q=np.fromfile(f"{SRC}/{DIR[p]}/{f['file']}",'<i2').reshape(-1,g['nlat'],g['nlon']);return np.where(q==-32768,np.nan,q.astype('f4')*f['scale']+f['offset'])
def take(p,n):
    if n=='acc': # all the rain since the run began, mm
        a=np.cumsum(raw(p,'tp'),0);a=a[[MAN[p]['steps'].index(h) for h in HRS[p]]];return a[:,58:263] if p=='i' else a
    a=raw(p,n);st=MAN[p]['steps'];ix=[st.index(h) for h in HRS[p]]
    if n=='tp': # each step holds the rain since the step before it -> mm per hour (ICON, COSMO) or per 3 hours (ECMWF) at every time shown
        c=np.cumsum(a,0);o=[c[0]*0]
        for k in range(1,len(ix)):o.append((c[ix[k]]-c[ix[k-1]])*(3 if p=='e' else 1)/(HRS[p][k]-HRS[p][k-1]))
        a=np.stack(o)
    else:a=a[ix]
    return a[:,58:263] if p=='i' else a # ICON-IL: only the latitudes the maps show
def pack(j):
    p,n=j;wind=n[0]=='w';na=[];s=2 if p=='i' and wind else 1
    if wind:
        u,v=('u10','v10') if n=='w' else('u_'+n[2:],'v_'+n[2:]);a=np.concatenate([take(p,u)[:,::s,::s],take(p,v)[:,::s,::s]],1);r=float(np.abs(a).max())+.1;lo,hi=-r,r
    else:
        a=take(p,n);na=[int(i) for i in np.nonzero(np.isnan(a).any((1,2)))[0]];lo,hi=(0,60) if n=='tp' else (0,max(20,float(np.nanmax(a)))) if n=='acc' else (0,100) if n in('tcc','rh2m') or n[:2]=='r_' else (0,4000) if n=='cape' else (float(np.nanmin(a)),float(np.nanmax(a)))
    q=np.nan_to_num(np.clip((a-lo)/(hi-lo),0,1))
    if n in('tp','cape','acc'):q=np.sqrt(q)
    b=np.round(q*255).astype('u1')
    if p!='e' and(n in('tcc','rh2m') or n[:2]=='r_'):u=5 if n=='tcc' else 3;b=(np.round(b/u)*u).astype('u1') # steps of 1-2 %, so that the hourly files stay light
    k,h,w=b.shape;cols=max(1,min(k,int(np.sqrt(k*h/w))+1));R=-(-k//cols);o=np.zeros((R*h,cols*w),'u1')
    for i in range(k):o[i//cols*h:(i//cols+1)*h,i%cols*w:(i%cols+1)*w]=b[i]
    f=f'{OUT}/m-{p}-{n}.webp';Image.fromarray(o).convert('RGB').save(f,lossless=True,method=4)
    c=None
    if p=='e' and(n=='msl' or n[:2]=='gh'): # centres of highs and lows worth a name
        c=[];need=.9 if n=='msl' else 1.1
        for x in a:
            s=gf(x,4,mode='nearest');l=[]
            for t,flt in((0,minimum_filter),(1,maximum_filter)):
                for y,z in np.argwhere(s==flt(s,size=45)):
                    if 7<y<98 and 9<z<141 and abs(s[max(0,y-22):y+23,max(0,z-22):z+23].mean()-s[y,z])>need:l.append([t,round(27+z*.1,1),round(37.5-y*.1,1),int(round(float(x[y,z])))])
            c.append(l)
    return p,n,[w,h,cols,k,round(lo,3),round(hi,3)]+([na] if na else []),c,os.path.getsize(f)
if __name__=='__main__':
    J=[(p,n) for p in'ice' for n in MAN[p]['fields'] if n[0] not in'uv']+[(p,k) for p in'ice' for k in('w','acc')]+[(p,'w_'+l) for p in'ce' for l in LV]
    M={p:{'run':MAN[p]['run'],'h':HRS[p],'a':{},'c':{}} for p in'ice'};S={'i':0,'c':0,'e':0};big=[]
    with ProcessPoolExecutor(4) as ex:
        for p,n,a,c,z in ex.map(pack,J):
            M[p]['a'][n]=a;S[p]+=z;big.append((z//1024,p+'-'+n))
            if c:M[p]['c'][n]=c
    M['i']['box']=[32,34.55,37,29.45]
    for p in'ce':g=MAN[p]['grid'];M[p]['box']=[g['lon0'],g['lat0'],round(g['lon0']+g['dlon']*(g['nlon']-1),3),round(g['lat0']+g['dlat']*(g['nlat']-1),3)]
    json.dump(M,open(f'{OUT}/maps.json','w'),separators=(',',':'));print(len(J),'maps',{k:v//1024 for k,v in S.items()},'KB, largest',sorted(big)[-6:],{p:M[p]['box'] for p in M},'done')
