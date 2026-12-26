"""The forecast of every town (spots.json) from ICON-IL, COSMO-IL and ECMWF, by the rules of fc.py: one small file for each, f/<its place in the list>.json = {date: {d: day as in fc.json, h: hours}}.
spots.py [address of the published site]. spots-h.npz keeps the hours since midnight, for a run that starts in the middle of a day"""
import io,json,math,os,shutil,sys,urllib.request
import numpy as np
from datetime import datetime,timedelta,timezone
from scipy.ndimage import uniform_filter
import fc
from fc import IL,MAN,OUT,PART,WT,raw
TW=json.load(open(f'{OUT}/spots.json'));LO=np.array([t[1] for t in TW]);LA=np.array([t[2] for t in TW]);N=len(TW)
run0=lambda k:int(datetime.strptime(MAN[k]['run'],'%Y-%m-%dT%H:%MZ').replace(tzinfo=timezone.utc).timestamp())//3600
def at(k):g=MAN[k]['grid'];return np.round((LA-g['lat0'])/g['dlat']).astype(int),np.round((LO-g['lon0'])/g['dlon']).astype(int)
def box(A,n,y,x):return uniform_filter(np.nan_to_num(A),size=(1,n,n) if A.ndim==3 else n,mode='nearest')[...,y,x]
def split(c,L):
    c=np.clip(c/100,0,1);t=1-np.prod([1-l for l in L],0);k=np.where(t>.03,c/np.maximum(t,.03),0);o=[np.round(100*np.minimum(1,l*k)) for l in L];o[0]=np.where(t>.03,o[0],np.round(100*c));return o
def near(k):
    """-> {hour: array [temperature, cloud, rain, gust, low, middle, high][town]}, every hour of a local run"""
    y,x=at(k);T,C,R,G=(raw(k,n) for n in('t2m','tcc','tp','gust'));V=[np.round(T[:,y,x],1),np.round(box(C,7,y,x)),np.round(box(R,7,y,x),2),np.round(np.nan_to_num(G[:,y,x])*3.6)];Y=fc.layers(k)
    bad=np.isnan(T[:,y,x]).any(1)|np.isnan(C).all((1,2))
    if Y:V+=split(V[1],[box(f,7,y,x) for f in Y])
    V=np.stack(V,1);return {run0(k)+h:V[i] for i,h in enumerate(MAN[k]['steps']) if not bad[i]}
def far():
    """ECMWF hour by hour; between its steps in a straight line, with the rain shared out"""
    st=MAN['e']['steps'];n=[i for i,h in enumerate(st) if h<=216];y,x=at('e');T,C,R,G=(raw('e',k)[n] for k in('t2m','tcc','tp','gust'));w=np.hypot(raw('e','u10')[n],raw('e','v10')[n]);ok=np.isfinite(G)&(w>3);G=np.where(np.isfinite(G),G,w*(np.median(G[ok]/w[ok]) if ok.any() else 1.5))
    Y=fc.layers('e');V=[np.nan_to_num(T[:,y,x]),box(C,3,y,x),box(R,3,y,x),np.nan_to_num(G[:,y,x])]+[box(f[n],3,y,x) for f in Y or []];r0=run0('e');o={}
    for i in range(1,len(n)):
        a,b=st[n[i-1]],st[n[i]]
        for h in range(a+(i>1),b+1):
            f=(h-a)/(b-a);m=lambda j:V[j][i-1]*(1-f)+V[j][i]*f;q=[np.round(m(0),1),np.round(m(1),1),np.round(np.maximum(0,V[2][i])/(b-a),2),np.round(m(3)*3.6,1)]
            o[r0+h]=np.stack(q+(split(q[1],[m(j) for j in(4,5,6)]) if Y else []))
    return o
def chance(D):
    """as in fc.py, for all the towns at once: {date: array [part][town]}"""
    M=[(k,raw(k,'tp'),MAN[k]['steps'],run0(k),*at(k)) for k in'ice'];out={}
    for ds in D:
        d=datetime.strptime(ds,'%Y-%m-%d');out[ds]=[]
        for a,b in PART:
            a,b=(d.replace(hour=h,tzinfo=IL).timestamp()/3600 for h in(a,b));p=np.zeros(N);W=0;n=0
            for k,A,st,r0,y,x in M:
                s=np.zeros(A.shape[1:],'f4');cov=0
                for i in range(1,len(st)):
                    u,v=r0+st[i-1],r0+st[i];w=min(b,v)-max(a,u)
                    if w>0:s+=np.nan_to_num(A[i])*w/(v-u);cov+=w
                if cov>=(b-a)*.34:p+=WT[k]*np.minimum(1,box((s>=.2).astype('f4'),5 if k=='e' else 15,y,x)*1.25);W+=WT[k];n+=1
            out[ds].append((5*np.round(20*p/max(W,1)*(.95 if n>1 else .8))).astype(int))
    return out
SC=np.array([10,1,100,1,1,1,1])[:,None]
if __name__=='__main__':
    m0=int(datetime.now(IL).replace(hour=0,minute=0,second=0,microsecond=0).timestamp())//3600;S={'i':near('i'),'c':near('c')};E=far()
    # ECMWF knows only smooth hills: at each town and hour of the day its temperature is moved by what it misses, on the days that the local models cover
    B=np.zeros((24,N));c=np.zeros(24)
    for h,e in E.items():
        L=[S[k][h][0] for k in'ic' if h in S[k]]
        if L:B[h%24]+=np.mean(L,0)-e[0];c[h%24]+=1
    B=np.clip(B/np.maximum(c,1)[:,None],-8,8)
    for h in E:E[h]=E[h].copy();E[h][0]=np.round(E[h][0]+B[h%24],1)
    S['e']={h:v for h,v in E.items() if h<=min(E)+84};O={}
    for get in(lambda:open(f'{OUT}/spots-h.npz','rb').read(),lambda:urllib.request.urlopen(sys.argv[1]+'spots-h.npz',timeout=30).read()):
        try:
            z=np.load(io.BytesIO(get()))
            if str(z['n'])==str(N):
                for k in'ice':
                    for h,v in zip(z['h'+k],z['v'+k]):O.setdefault(k,{})[int(h)]=(v/SC)[:4 if v[4,0]<0 else 7]
        except Exception as x:print('no earlier hours:',type(x).__name__)
    for k in'ice':S[k]={h:v for h,v in sorted({**O.get(k,{}),**S[k]}.items()) if h>=m0}
    keep={'n':N}
    for k in'ice':
        H=[h for h in S[k] if h<m0+60];keep['h'+k]=np.array(H,'i4');keep['v'+k]=np.array([np.round(np.concatenate([S[k][h],-np.ones((7-len(S[k][h]),N))])*SC) for h in H],'i2')
    np.savez_compressed(f'{OUT}/spots-h.npz',**keep)
    # from here on the same steps as for the map's places
    fc.P={str(i):(float(LO[i]),float(LA[i])) for i in range(N)};Q={k:{str(h):[x.tolist() for x in v] for h,v in S[k].items()} for k in'ice'};E={**Q['e'],**{str(h):[x.tolist() for x in v] for h,v in E.items()}}
    o=fc.days(Q);H=fc.hours(Q,E);F=[d for d in H if d not in o]
    for d in F:o[d]={n:[max(t),min(t),round(sum(cl[7:17])/10),round(sum(mm[6:23]),1),max(gu[6:19]),round(sum(m for m,q in zip(mm[6:23],t[6:23]) if q<=1),1)] for n,(t,cl,mm,gu,*_) in H[d].items()}
    K=chance(o)
    for d,c in o.items():
        Y=fc.sky(Q,E,datetime.strptime(d,'%Y-%m-%d').date())
        for n in c:c[n]+=[Y.get(n),[int(p[int(n)]) for p in K[d]]]
    shutil.rmtree(f'{OUT}/f',ignore_errors=True);os.makedirs(f'{OUT}/f');z=0
    for n in fc.P:
        s=json.dumps({d:{'d':o[d][n],'h':H[d][n]} for d in o if d in H},separators=(',',':'));z+=len(s);open(f'{OUT}/f/{n}.json','w').write(s)
    print('towns:',N,'| days:',*o,'| ECMWF only:',*F,'|',z//N,'bytes each |',os.path.getsize(f'{OUT}/spots-h.npz')//1024,'KB kept')
