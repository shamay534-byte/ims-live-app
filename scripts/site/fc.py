"""The forecast of every place on the forecast map, from the mean of ICON-IL and COSMO-IL: highest and lowest temperature of each day,
cloud cover and strongest gust in daylight, rain and snow from 6 to 22. -> fc.json (days) and fc-h.json (the hours behind it, so that a run that starts in the middle
of a day is completed by the run before it). fc.py [address of the published fc-h.json]"""
import json,math,os,sys,urllib.request
import numpy as np
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
from mkmaps import MAN,raw,OUT
IL=ZoneInfo('Asia/Jerusalem')
P={'חרמון':(35.78,33.31),'טבריה':(35.54,32.79),'חיפה':(34.99,32.79),'תל אביב':(34.78,32.08),'ירושלים':(35.21,31.78),'אשדוד':(34.65,31.80),'ים המלח':(35.36,31.20),'באר שבע':(34.79,31.25),'מצפה רמון':(34.80,30.61),'אילת':(34.95,29.55),'צפת':(35.50,32.96)}
def series(k):
    """-> {hour since 1970: [[temperature], [cloud %], [rain mm in the hour], [gust km/h]]}, places in the order of P"""
    m=MAN[k];g=m['grid'];A=[raw(k,n) for n in('t2m','tcc','tp','gust')];r0=int(datetime.strptime(m['run'],'%Y-%m-%dT%H:%MZ').replace(tzinfo=timezone.utc).timestamp())//3600;o={}
    for i,h in enumerate(m['steps']):
        v=[[],[],[],[]]
        for lo,la in P.values():
            x=round((lo-g['lon0'])/g['dlon']);y=round((la-g['lat0'])/g['dlat']);a=np.s_[i,max(0,y-3):y+4,max(0,x-3):x+4] # about 15 km across
            v[0].append(round(float(A[0][i,y,x]),1));v[1].append(round(float(A[1][a].mean())));v[2].append(round(float(A[2][a].mean()),2) if h else 0);v[3].append(round(float(A[3][i,y,x])*3.6) if math.isfinite(A[3][i,y,x]) else 0)
        if all(math.isfinite(q) for w in v for q in w):o[str(r0+h)]=v
    return o
def sun(d,lo,la):
    """sunrise and sunset, UTC hours of the day"""
    n=d.timetuple().tm_yday;s=-23.44*math.cos(math.radians(360/365*(n+10)));w=math.degrees(math.acos(-math.tan(math.radians(la))*math.tan(math.radians(s))));b=math.radians(360/365*(n-81));e=9.87*math.sin(2*b)-7.53*math.cos(b)-1.5*math.sin(b);noon=12-lo/15-e/60;return noon-w/15,noon+w/15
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
            else:q=np.mean(v,0);c[n]=[round(float(q[0])),round(float(q[1])),round(float(q[2])),round(float(q[3]),1),round(float(q[4])),round(float(q[5]),1)] # high, low, cloud %, mm, gust km/h, mm of snow
        if len(c)==len(P):out[str(d)]=c
    return out
if __name__=='__main__':
    old={}
    for f in[lambda:json.load(open(f'{OUT}/fc-h.json')),lambda:json.load(urllib.request.urlopen(sys.argv[1],timeout=30))]:
        try:
            for k,v in f().items():old.setdefault(k,{}).update(v)
        except Exception as e:print('no earlier hours:',type(e).__name__)
    m0=int(datetime.now(IL).replace(hour=0,minute=0,second=0,microsecond=0).timestamp())//3600;S={}
    for k in'ic':new=series(k);S[k]={h:v for h,v in sorted({**old.get(k,{}),**new}.items()) if int(h)>=m0}
    o=days(S);json.dump(S,open(f'{OUT}/fc-h.json','w'),separators=(',',':'));json.dump({'run':{k:MAN[k]['run'] for k in'ic'},'d':o},open(f'{OUT}/fc.json','w'),ensure_ascii=False,separators=(',',':'))
    print('forecast from the models:',*o,os.path.getsize(f'{OUT}/fc-h.json')//1024,'KB')
