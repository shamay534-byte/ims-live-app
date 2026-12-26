"""Everything on the site that changes: 7-day forecast, station readings, warnings, and 24 h of rain radar.
Source: Israel Meteorological Service (public pages). Writes data.json and radar.json into the folder given.
Run every 5 minutes: python3 live.py OUT_DIR   (radar frames already in OUT_DIR/radar.json are reused)"""
import base64,io,json,os,re,sys,urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
import numpy as np
from PIL import Image
OUT=sys.argv[1];ROOT='https://ims.gov.il';HOURS=24
def get(p,tries=3):
    for i in range(tries):
        try:return urllib.request.urlopen(urllib.request.Request(ROOT+p,headers={'User-Agent':'Mozilla/5.0'}),timeout=25).read()
        except Exception as e:
            if getattr(e,'code',0)==404 or i==tries-1:return None
CITY={717:'חרמון',40:'טבריה',3:'חיפה',2:'תל אביב',1:'ירושלים',6:'אשדוד',80:'ים המלח',8:'באר שבע',76:'מצפה רמון',31:'אילת',50:'צפת'}
# --- radar: colours back to rain rate, as a level 0..255 (16 colour-bar steps x 15), 470 px, one grey image a frame
rs=json.loads(get('/he/radar_satellite'))['data'];bar=[(float(i['mark']),[int(i['color'][k:k+2],16) for k in(1,3,5)]) for i in rs['radar_colorbar']['items'].values()][::-1]
cs=np.array([c for _,c in bar],'f4');seg=np.concatenate([np.linspace(cs[i],cs[i+1],16,endpoint=False) for i in range(len(cs)-1)]+[cs[-1:]])
def level(b):
    a=np.array(Image.open(io.BytesIO(b)).convert('RGBA'));on=a[...,3]>0;o=np.zeros(on.shape,'f4')
    if on.any():
        u,inv=np.unique(a[on][:,:3],axis=0,return_inverse=True);o[on]=(np.array([((seg-c)**2).sum(1).argmin() for c in u.astype('f4')])+15)[inv.ravel()]
    q=Image.fromarray(np.clip(o,0,255).astype('u1')).resize((470,470),Image.BOX);s=io.BytesIO();q.save(s,'WEBP',lossless=True,method=4);return base64.b64encode(s.getvalue()).decode()
old={}
if os.path.exists(f'{OUT}/radar.json'):
    o=json.load(open(f'{OUT}/radar.json'));old=dict(zip(o['t'],o['f']))
last=datetime.strptime(re.search(r'_(\d{12})_',rs['types']['IMSRadar'][-1]['file_name'])[1],'%Y%m%d%H%M')
want=[(last-timedelta(minutes=5*i)).strftime('%Y%m%d%H%M') for i in range(HOURS*12,-1,-1)]
def frame(t):
    if t in old:return old[t]
    p=f"{os.environ.get('RADAR_CACHE','')}/{t}.png"
    b=open(p,'rb').read() if os.path.exists(p) else get(f'/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_{t}_0.png')
    try:return level(b) if b else None
    except Exception:return None
with ThreadPoolExecutor(8) as ex:fr=list(ex.map(frame,want))
k=[(t,f) for t,f in zip(want,fr) if f]
tot=[int((np.array(Image.open(io.BytesIO(base64.b64decode(f))).convert('L'))>30).sum()) for _,f in k]
json.dump({'s':tot,'t':[t for t,_ in k],'f':[f for _,f in k],'marks':[m for m,_ in bar]},open(f'{OUT}/radar.json','w'),separators=(',',':'))
# --- forecast, stations, warnings. If their pages fail, the radar above is already saved and the last data.json stays
def forecast():
    with ThreadPoolExecutor(8) as ex:
        raw=dict(zip(CITY,ex.map(lambda l:get(f'/he/city_portal/{l}',2),CITY)))
    P={l:json.loads(b)['data'] for l,b in raw.items() if b}
    days=[]
    for d,v in P[2]['forecast_data'].items():
        if not v.get('daily'):continue
        H=list((v.get('hourly') or {}).values());f=lambda k:[float(x.get(k) or 0) for x in H] or [0]
        c={}
        for l,n in CITY.items():
            q=(P.get(l,{}).get('forecast_data',{}).get(d) or {}).get('daily')
            if q:c[n]=[int(q['weather_code']),int(q['minimum_temperature']),int(q['maximum_temperature'])]
        days.append({'date':d,'text':((v.get('country') or {}).get('description') or '').strip(),'c':c,'mm':round(sum(f('rain')),1),'chance':int(max(f('rain_chance'))),'gust':int(max(f('gust_speed')))})
    ST={'MEROM GOLAN PICMAN':'מרום גולן','KEFAR BLUM':'כפר בלום','ZEFAT HAR KENAAN':'צפת','HAIFA TECHNION':'חיפה','TEL AVIV COAST':'תל אביב','JERUSALEM CENTRE':'ירושלים','BEER SHEVA BGU':'באר שבע','SEDOM':'סדום','YOTVATA':'יטבתה'}
    x=get('/sites/default/files/ims_data/xml_files/imslasthour.xml').decode();S={}
    for o in re.findall(r'<Observation>(.*?)</Observation>',x,re.S):
        g=lambda t:(re.search(f'<{t}>(.*?)</{t}>',o) or [0,''])[1]
        n=g('stn_name')
        if n in ST and g('TD') and (n not in S or g('time_obs')>S[n]['t']):S[n]={'n':ST[n],'t':g('time_obs')[:16],'td':float(g('TD')),'ws':round(float(g('WS') or 0)*3.6),'rh':int(float(g('RH') or 0))}
    W=[]
    for w in (P[2].get('all_warnings') or {}).values():
        W.append({'text':re.sub(r'\s+',' ',w['text']).strip(),'sev':int(w['severity_id']),'from':w['valid_from'],'to':w['valid_to']})
    json.dump({'days':days,'st':[S[k] for k in ST if k in S],'warn':W},open(f'{OUT}/data.json','w'),ensure_ascii=False,separators=(',',':'))
    return f'{len(days)} days {len(S)} stations {len(W)} warnings'
try:said=forecast()
except Exception as e:said=f'::warning::forecast not refreshed ({type(e).__name__})'
print(said,flush=True)
print(len(k),'radar frames',k[0][0],k[-1][0],os.path.getsize(f'{OUT}/radar.json')//1024,'KB')
