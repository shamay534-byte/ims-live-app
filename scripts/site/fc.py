"""The forecast of every place on the forecast map, from ICON-IL and COSMO-IL and, with half their weight, ECMWF; after their 3 days from ECMWF alone: highest and lowest temperature of each day,
cloud cover and strongest gust in daylight, rain and snow from 6 to 22. -> fc.json (days) and fc-h.json (the hours behind it, so that a run that starts in the middle
of a day is completed by the run before it). fc.py [address of the published fc-h.json]"""
import json,math,os,sys,urllib.request
import numpy as np
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
from mkmaps import MAN,raw,OUT
IL=ZoneInfo('Asia/Jerusalem')
P={'חרמון':(35.78,33.31),'טבריה':(35.54,32.79),'חיפה':(34.99,32.79),'תל אביב':(34.78,32.08),'ירושלים':(35.21,31.78),'אשדוד':(34.65,31.80),'ים המלח':(35.36,31.20),'באר שבע':(34.79,31.25),'מצפה רמון':(34.80,30.61),'אילת':(34.95,29.55),'צפת':(35.50,32.96)}
def layers(k):
    """clouds low, middle and high (0..1) at every step, from the humidity at the pressure levels; None where the run has no levels"""
    F=MAN[k]['fields'];o=[]
    if any(f'r_{l}' not in F for l in(925,850,700,500,300,250)):return None
    for A,t0,w in(((925,850),82,16),((700,500),70,25),((300,250),78,20)):
        B=[]
        for l in A:
            r=raw(k,f'r_{l}')
            if k=='c' and f't_{l}' in F: # COSMO counts humidity over water; in cold air clouds are ice, as ECMWF counts it
                t=raw(k,f't_{l}');ew=np.exp(17.67*t/(t+243.5));ei=np.exp(22.46*t/(t+272.62));a=np.clip((t+23)/23,0,1)**2;r=r*ew/(a*ew+(1-a)*ei)
            B.append(np.nan_to_num(r))
        o.append(np.clip((np.maximum(*B)-t0)/w,0,1))
    return o
def split(c,L):
    """the cloud cover c (%) shared between the three layers as the humidity shows, so that together they cover just that much"""
    c=min(1,max(0,c/100));t=1-np.prod([1-x for x in L])
    return [round(100*min(1,x*c/t)) for x in L] if t>.03 else [round(100*c),0,0]
def series(k):
    """-> {hour since 1970: [[temperature], [cloud %], [rain mm in the hour], [gust km/h], and where the run has them [low], [middle], [high cloud %]]}, places in the order of P"""
    m=MAN[k];g=m['grid'];A=[raw(k,n) for n in('t2m','tcc','tp','gust')];r0=int(datetime.strptime(m['run'],'%Y-%m-%dT%H:%MZ').replace(tzinfo=timezone.utc).timestamp())//3600;o={};Y=layers(k)
    for i,h in enumerate(m['steps']):
        v=[[],[],[],[]]
        for lo,la in P.values():
            x=round((lo-g['lon0'])/g['dlon']);y=round((la-g['lat0'])/g['dlat']);a=np.s_[i,max(0,y-3):y+4,max(0,x-3):x+4] # about 15 km across
            v[0].append(round(float(A[0][i,y,x]),1));v[1].append(round(float(A[1][a].mean())));v[2].append(round(float(A[2][a].mean()),2) if h else 0);v[3].append(round(float(A[3][i,y,x])*3.6) if math.isfinite(A[3][i,y,x]) else 0)
            if Y:
                if len(v)<5:v+=[[],[],[]]
                for q,x1 in enumerate(split(v[1][-1],[float(f[a].mean()) for f in Y])):v[4+q].append(x1)
        if all(math.isfinite(q) for w in v for q in w):o[str(r0+h)]=v
    return o
def sun(d,lo,la):
    """sunrise and sunset, UTC hours of the day"""
    n=d.timetuple().tm_yday;s=-23.44*math.cos(math.radians(360/365*(n+10)));w=math.degrees(math.acos(-math.tan(math.radians(la))*math.tan(math.radians(s))));b=math.radians(360/365*(n-81));e=9.87*math.sin(2*b)-7.53*math.cos(b)-1.5*math.sin(b);noon=12-lo/15-e/60;return noon-w/15,noon+w/15
def sky(S,E,d):
    """low, middle and high cloud (%) in daylight of day d for every place: the mean of COSMO and ECMWF (ICON comes without levels)"""
    o={}
    for j,(n,(lo,la)) in enumerate(P.items()):
        a,b=sun(d,lo,la);z=int(datetime(d.year,d.month,d.day,tzinfo=timezone.utc).timestamp())//3600;v=[]
        for Q in(S.get('c',{}),E):
            H=[Q[str(z+h)] for h in range(24) if a<=h<=b and len(Q.get(str(z+h),[]))>6]
            if len(H)>4:v.append([np.mean([q[4+i][j] for q in H]) for i in range(3)])
        if v:o[n]=[round(float(x)) for x in np.mean(v,0)]
    return o
WT={'i':2,'c':2,'e':1} # ECMWF is coarser, so it counts for less where the local models reach
def mean(V):
    """weighted mean of [(model, values)], temperatures first: ECMWF's may pull them only so far, for its hills are lower than the real ones"""
    A=[(WT[k],np.array(v,float)) for k,v in V];b=[a for (k,_),(_,a) in zip(V,A) if k!='e']
    if b and len(b)<len(A):
        m=np.mean(b,0);e=A[-1][1];T=2 if e.ndim==1 else 1;e[:T]=np.clip(e[:T],m[:T]-3,m[:T]+3)
    return sum(w*a for w,a in A)/sum(w for w,_ in A)
def days(S):
    out={};t=lambda h:datetime.fromtimestamp(int(h)*3600,IL);D=sorted({t(h).date() for k in'ic' for h in S[k]})
    for d in D:
        c={}
        for j,(n,(lo,la)) in enumerate(P.items()):
            a,b=sun(d,lo,la);z=int(datetime(d.year,d.month,d.day,tzinfo=timezone.utc).timestamp())//3600;v=[]
            for k in'ic':
                H=[h for h in S[k] if t(h).date()==d];hr={t(h).hour for h in H}
                if not set(range(19))<=hr:break # the whole night and day are needed
                L=[h for h in H if a<=int(h)-z<=b];R=[h for h in H if 6<=t(h).hour<=22];T=[S[k][h][0][j] for h in H];v.append([max(T),min(T),np.mean([S[k][h][1][j] for h in L]),sum(S[k][h][2][j] for h in R),max([S[k][h][3][j] for h in L if len(S[k][h])>3] or [0]),sum(S[k][h][2][j] for h in R if S[k][h][0][j]<=1.3)])
            else:
                v=list(zip('ic',v));H=[h for h in S.get('e',{}) if t(h).date()==d] # ECMWF, where it covers the day too
                if set(range(6,23))<={t(h).hour for h in H} and len(H)>17:
                    Q=S['e'];L=[h for h in H if a<=int(h)-z<=b];R=[h for h in H if 6<=t(h).hour<=22];T=[Q[h][0][j] for h in H];v.append(('e',[max(T),min(T),np.mean([Q[h][1][j] for h in L]),sum(Q[h][2][j] for h in R),max(Q[h][3][j] for h in L),sum(Q[h][2][j] for h in R if Q[h][0][j]<=1)]))
                q=mean(v);c[n]=[round(float(q[0])),round(float(q[1])),round(float(q[2])),round(float(q[3]),1),round(float(q[4])),round(float(q[5]),1)] # high, low, cloud %, mm, gust km/h, mm of snow
        if len(c)==len(P):out[str(d)]=c
    return out
def late():
    """ECMWF hour by hour: [[temperature], [cloud], [rain], [gust]] as in series; between its steps the values run in a straight line and the rain is shared out"""
    m=MAN['e'];g=m['grid'];st=m['steps'];r0=int(datetime.strptime(m['run'],'%Y-%m-%dT%H:%MZ').replace(tzinfo=timezone.utc).timestamp())//3600;n=[i for i,h in enumerate(st) if h<=216];A=[raw('e',k) for k in('t2m','tcc','tp','gust')]+(layers('e') or []);o={};V=[]
    w=np.hypot(raw('e','u10'),raw('e','v10'));ok=np.isfinite(A[3])&(w>3);A[3]=np.where(np.isfinite(A[3]),A[3],w*(np.median(A[3][ok]/w[ok]) if ok.any() else 1.5)) # steps that come without gusts: from the wind, by the usual ratio
    for q,(lo,la) in enumerate(P.values()):
        x=round((lo-g['lon0'])/g['dlon']);y=round((la-g['lat0'])/g['dlat']);V.append([[float(np.nan_to_num(f[i,y-1:y+2,x-1:x+2].mean() if j not in(0,3) else f[i,y,x])) for i in n] for j,f in enumerate(A)])
    for i in range(1,len(n)):
        a,b=st[n[i-1]],st[n[i]]
        for h in range(a+(i>1),b+1):
            f=(h-a)/(b-a);mix=lambda j,k=1:[round((v[j][i-1]*(1-f)+v[j][i]*f)*k,1) for v in V];o[str(r0+h)]=[mix(0),mix(1),[round(max(0,v[2][i])/(b-a),2) for v in V],mix(3,3.6)]
            if len(A)>4:q=list(zip(*[split(c,[v[j][i-1]*(1-f)+v[j][i]*f for j in(4,5,6)]) for c,v in zip(o[str(r0+h)][1],V)]));o[str(r0+h)]+=[list(x) for x in q]
    return o
def hours(S,E):
    """-> {date: {place: [[temperature], [cloud], [rain mm], [gust], and [low], [middle], [high cloud]] of the 24 hours}}: ICON and COSMO with ECMWF at half their weight, else ECMWF"""
    out={};d0=datetime.now(IL).date()
    for i in range(8):
        d=d0+timedelta(i);R=[]
        for h in range(24):
            k=str(int(datetime(d.year,d.month,d.day,h,tzinfo=IL).timestamp())//3600);L=[(m,(Q[k]+[[0]*len(P)])[:4]) for m,Q in(('i',S['i']),('c',S['c']),('e',E)) if k in Q];R.append(mean(L) if L else None)
        ok=[h for h in range(24) if R[h] is not None]
        if len(ok)<18:continue
        R=[R[min(ok,key=lambda q:abs(q-h))] for h in range(24)] # an hour that no run holds takes its neighbour
        Y=[]
        for h in range(24): # the clouds of every hour by height, from COSMO and ECMWF
            k=str(int(datetime(d.year,d.month,d.day,h,tzinfo=IL).timestamp())//3600);L=[Q[k][4:7] for Q in(S.get('c',{}),E) if len(Q.get(k,[]))>6];Y.append(np.mean(np.array(L,float),0) if L else None)
        yk=[h for h in range(24) if Y[h] is not None]
        if len(yk)>=18:Y=[Y[min(yk,key=lambda q:abs(q-h))] for h in range(24)]
        else:Y=None
        out[str(d)]={n:[[round(float(R[h][0][j])) if q==0 else round(float(R[h][q][j]),2) if q==2 else round(float(R[h][q][j])) for h in range(24)] for q in range(4)]+([[round(float(Y[h][q][j])) for h in range(24)] for q in range(3)] if Y else []) for j,n in enumerate(P)}
    return out
PART=[(6,23),(6,11),(11,17),(17,23)] # the day, morning, noon, evening
def chance(D):
    """-> {date: {place: chance of rain in % for every PART}}. For each model the share of the land within about 20 km that gets 0.2 mm or more; then the models together"""
    M=[]
    for k in'ice':
        m=MAN[k];M.append((k,raw(k,'tp'),m['grid'],m['steps'],datetime.strptime(m['run'],'%Y-%m-%dT%H:%MZ').replace(tzinfo=timezone.utc).timestamp()/3600))
    out={}
    for ds in D:
        d=datetime.strptime(ds,'%Y-%m-%d');out[ds]={}
        for n,(lo,la) in P.items():
            out[ds][n]=[]
            for a,b in PART:
                a,b=(d.replace(hour=h,tzinfo=IL).timestamp()/3600 for h in(a,b));V=[]
                for k,A,g,st,r0 in M:
                    x=round((lo-g['lon0'])/g['dlon']);y=round((la-g['lat0'])/g['dlat']);q=2 if k=='e' else 7;s=0;cov=0
                    for i in range(1,len(st)):
                        u,v=r0+st[i-1],r0+st[i];w=min(b,v)-max(a,u)
                        if w>0:s=s+np.nan_to_num(A[i,max(0,y-q):y+q+1,max(0,x-q):x+q+1])*w/(v-u);cov+=w
                    if cov>=(b-a)*.34:V.append((WT[k],min(1,float((s>=.2).mean())*1.25)))
                p=sum(w*v for w,v in V)/sum(w for w,_ in V) if V else 0
                out[ds][n].append(int(5*round(20*p*(.95 if len(V)>1 else .8))))
    return out
if __name__=='__main__':
    old={}
    for f in[lambda:json.load(open(f'{OUT}/fc-h.json')),lambda:json.load(urllib.request.urlopen(sys.argv[1],timeout=30))]:
        try:
            for k,v in f().items():old.setdefault(k,{}).update(v)
        except Exception as e:print('no earlier hours:',type(e).__name__)
    m0=int(datetime.now(IL).replace(hour=0,minute=0,second=0,microsecond=0).timestamp())//3600;S={}
    E=late();old.setdefault('e',{});h1=int(min(E,key=int))+84
    for k in'ice':new=series(k) if k!='e' else {h:v for h,v in E.items() if int(h)<=h1};S[k]={h:v for h,v in sorted({**old.get(k,{}),**new}.items()) if int(h)>=m0}
    E={**S['e'],**E};o=days(S);H=hours(S,E);far=[]
    for d,c in H.items(): # the later days: rain, clouds, gusts and snow of ECMWF; the page keeps the service's temperatures there
        if d in o:continue
        far.append(d);o[d]={n:[max(t),min(t),round(sum(cl[7:17])/10),round(sum(mm[6:23]),1),max(gu[6:19]),round(sum(m for m,q in zip(mm[6:23],t[6:23]) if q<=1),1)] for n,(t,cl,mm,gu,*_) in c.items()}
    for d,c in o.items(): # how high the clouds are: a seventh value, [low, middle, high]
        for n,l in sky(S,E,datetime.strptime(d,'%Y-%m-%d').date()).items():c[n].append(l)
    for d,c in chance(o).items(): # an eighth value: the chance of rain
        for n,l in c.items():o[d][n]+=[None]*(7-len(o[d][n]))+[l]
    json.dump(S,open(f'{OUT}/fc-h.json','w'),separators=(',',':'));json.dump({'run':{k:MAN[k]['run'] for k in'ic'},'d':o,'e':far,'h':H},open(f'{OUT}/fc.json','w'),ensure_ascii=False,separators=(',',':'))
    print('forecast from the models:',*o,'| ECMWF:',*far,'|',os.path.getsize(f'{OUT}/fc.json')//1024,'KB |',os.path.getsize(f'{OUT}/fc-h.json')//1024,'KB')
