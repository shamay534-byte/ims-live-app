"""All the weather stations of the Israel Meteorological Service, one record each: stations.py OUT_DIR -> obs.json,
and obs-h.json with the last 24 hours

Two public files are joined: the last hour in steps of 10 minutes (imslasthour.xml, about 80 stations), and the hourly
file (observ.xml, about 100 stations: airports and rain gauges too, dew point, sea-level pressure, rain over 6, 12 and 24 hours).
A value comes from the 10-minute file when it is there. Times are Israel time. Speeds are in km/h, rain in mm."""
import json,os,re,sys,urllib.request
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
ROOT='https://ims.gov.il/sites/default/files/ims_data/xml_files/';IL=ZoneInfo('Asia/Jerusalem')
NAME={'Ashalim 1':'אשלים 1','Ashalim 3':'אשלים 3','Herzliyya Airport IAA':'הרצליה','Bet Dagan':'בית דגן','Lod Airport IAA':'נתב״ג','Mahanayim Airport IAA':'מחניים','Ramon Airport IAA':'נמל התעופה רמון','Merom Golan Picman':'מרום גולן','Ayyelet Hashahar':'איילת השחר','Harashim':'חרשים','Shave Ziyyon':'שבי ציון','Afeq':'אפק','Haifa Refineries':'חיפה, בתי הזיקוק','Bet Zayda':'בית צידה','Avne Etan':'אבני איתן','Haifa University':'חיפה, האוניברסיטה','Haifa Technion':'חיפה, הטכניון','Yavneel':'יבנאל','Tavor Kadoorie':'תבור, כדורי','En Hashofet':'עין השופט','En Karmel':'עין כרמל','Nazareth':'נצרת','Afula Nir Haemeq':'עפולה, ניר העמק','Zikhron Yaaqov':'זיכרון יעקב','Hadera Port':'חדרה, הנמל','Tel Yosef':'תל יוסף','Sede Eliyyahu':'שדה אליהו','Eden Farm':'חוות עדן','Tiberias':'טבריה','Hakfar Hayarok':'הכפר הירוק','Qarne Shomeron':'קרני שומרון','Itamar':'איתמר','Har Harasha':'הר חרשה','Gilgal':'גלגל','Nahshon':'נחשון','Bet Haarava':'בית הערבה','Ashdod Port':'אשדוד, הנמל','Beit Jimal':'בית ג׳מאל','Gat':'גת','Netiv Halamed He':'נתיב הל״ה','Dorot':'דורות','Shani':'שני','Besor Farm':'חוות הבשור','Lahav':'להב','Nevatim':'נבטים','Beer Sheva University':'באר שבע','Ezuz':'עזוז','Avdat':'עבדת','Mizpe Ramon':'מצפה רמון','Neot Smadar':'נאות סמדר','Yotvata':'יטבתה','Dafna':'דפנה','Kefar Giladi':'כפר גלעדי','Kefar Blum':'כפר בלום','Zefat Har Kenaan':'צפת','Elon':'אילון','Rosh Haniqra':'ראש הנקרה','Gamla':'גמלא','Ammiad':'עמיעד','Eshhar':'אשחר','Deir Hanna':'דיר חנא','Kefar Nahum':'כפר נחום','Massada':'מסדה','Zemah':'צמח','Maale Gilboa':'מעלה גלבוע','Galed':'גלעד','En Hahoresh':'עין החורש','Ariel':'אריאל','Maale Adummim':'מעלה אדומים','Tel Aviv Coast':'תל אביב, החוף','Jerusalem Centre':'ירושלים','Nizzan':'ניצן','Qevuzat Yavne':'קבוצת יבנה','Hafez Hayyim':'חפץ חיים','Zova':'צובה','Negba':'נגבה','Rosh Zurim':'ראש צורים','Metzoke Dragot':'מצוקי דרגות','Arad':'ערד','Ashqelon Port':'אשקלון, הנמל','Ashalim':'אשלים','Zomet Hanegev':'צומת הנגב','Sede Boqer':'שדה בוקר','Sedom':'סדום','Hazeva':'חצבה','Paran':'פארן','Elat':'אילת','Haifa Airport IAA':'חיפה, שדה התעופה','Amasa MOP':'עמשא','Zman Midbar MOP':'זמן מדבר','Masada MOP':'מצדה','Effe MOP':'אפעה','Ashalim 2 MOP':'אשלים 2','Ashalim 4 MOP':'אשלים 4','Ashalim 5 MOP':'אשלים 5','Mahane Hayon MOP':'מחנה חיון','Har Saggi MOP':'הר שגיא','En Gedi MOP':'עין גדי','Shdema MOP':'שדמה','Nabi Musa':'נבי מוסא','Nahal Shita MOP':'נחל שיטה','Hanokdim MOP':'הנוקדים','Carmel MOP':'כרמל','Paran Road 10 MOP':'פארן, כביש 10','Nahal Nehushtan MOP':'נחל נחושתן'}
SAME={'BEER SHEVA BGU':'BEER SHEVA UNIVERSITY'} # the same place under another name
ALSO={'BET DAGAN RAD':'BET DAGAN'}              # only adds what the main one lacks (radiation)
# hourly name -> (ours, factor). Wind arrives in tenths of m/s
HOUR={'TT':('t',.1),'TD':('dew',.1),'RH':('rh',1),'FF':('ws',.36),'DD':('wd',1),'FM1':('gust',.36),'PP':('msl',.1),'PO':('p',.1),'R01':('r1',.1),'R06':('r6',.1),'R12':('r12',.1),'R24':('r24',.1),'VV':('vis',1),'SNO':('snow',1),'TW':('sea',.1)}
TEN={'TD':('t',1),'RH':('rh',1),'WS':('ws',3.6),'WD':('wd',1),'WSmax':('gust',3.6),'TG':('tg',1),'BP':('p',1),'Grad':('sun',1),'Rain':('r10',1)}
OK={'t':(-25,52),'tg':(-25,75),'dew':(-45,35),'sea':(5,45),'rh':(0,100),'ws':(0,200),'gust':(0,250),'wd':(0,360),'msl':(960,1050),'p':(800,1080),'sun':(0,1500),'r10':(0,80),'r1':(0,200),'r6':(0,400),'r12':(0,500),'r24':(0,700),'vis':(0,1e5),'snow':(0,400)}
def get(n):return urllib.request.urlopen(urllib.request.Request(ROOT+n,headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read().decode()
tag=lambda o,t:(re.search(f'<{t}>(.*?)</{t}>',o) or [0,''])[1].strip()
blocks=lambda x:re.findall(r'<Observation>(.*?)</Observation>',x,re.S)
def put(d,k,v,f):
    try:v=float(v)*f
    except ValueError:return
    lo,hi=OK[k]
    if lo<=v<=hi:v=round(v,1);d[k]=int(v) if v==int(v) else v
def hourly(x):
    """-> {NAME: {n, c: [lon, lat], h, t: Israel time, v: values}}, newest hour of each station, not older than 3 hours"""
    S={}
    for o in blocks(x):
        n=tag(o,'StationName');t=tag(o,'DateTime')
        if n.upper() in S and S[n.upper()]['t']>=t:continue
        v={}
        for k,q in re.findall(r'<ParameterShortName>(\w+)</ParameterShortName>\s*<ParameterValue>([^<]+)</ParameterValue>',o):
            if k in HOUR:put(v,HOUR[k][0],q,HOUR[k][1])
        if v:S[n.upper()]={'n':NAME.get(n,n.replace(' MOP','').replace(' IAA','')),'c':[round(float(tag(o,'StationLongitude')),4),round(float(tag(o,'StationLatitude')),4)],'h':int(float(tag(o,'StationHeight') or 0)),'t':t,'v':v}
    for s in S.values():s['t']=datetime.strptime(s['t'],'%Y-%m-%d %H:%M').replace(tzinfo=timezone.utc).astimezone(IL).strftime('%Y-%m-%dT%H:%M')
    top=max(s['t'] for s in S.values());lim=(datetime.fromisoformat(top)-timedelta(hours=3)).isoformat()[:16]
    return {k:s for k,s in S.items() if s['t']>=lim}
def ten(x):
    """-> {NAME: (time, values, rain of the last hour)}, newest reading of each station"""
    S={}
    for o in blocks(x):S.setdefault(tag(o,'stn_name'),{})[tag(o,'time_obs')[:16]]=o
    out={}
    for n,T in S.items():
        for t in sorted(T,reverse=True):
            v={}
            for k,(q,f) in TEN.items():put(v,q,tag(T[t],k),f)
            if not v:continue
            last=sorted(T)[-6:];rain=[{} for _ in last]
            for d,u in zip(rain,last):put(d,'r10',tag(T[u],'Rain'),1)
            if len(last)==6 and all('r10' in d for d in rain):v['r1']=round(sum(d['r10'] for d in rain),1)
            out[n]=(t,v);break
    return out
def past(hx,mx,S,now,f):
    """the last 24 hours -> obs-h.json {t: [times], n: [stations], v: {variable: ["value,,value" for every time]}}. Hours come from the hourly file; the
    steps of 10 minutes are collected from refresh to refresh"""
    T={};lim=(now-timedelta(hours=24)).isoformat()[:16]
    try:
        o=json.load(open(f))
        for k,R in o['v'].items():
            for t,r in zip(o['t'],R):
                for n,v in zip(o['n'],r.split(',')) if r else ():
                    if v:T.setdefault(t,{}).setdefault(n,{})[k]=float(v)
    except Exception as e:print('no earlier stations file,',type(e).__name__)
    for o in blocks(hx) if hx else ():
        n=tag(o,'StationName').upper()
        if n not in S:continue
        t=datetime.strptime(tag(o,'DateTime'),'%Y-%m-%d %H:%M').replace(tzinfo=timezone.utc).astimezone(IL).strftime('%Y-%m-%dT%H:%M');v={}
        for k,q in re.findall(r'<ParameterShortName>(\w+)</ParameterShortName>\s*<ParameterValue>([^<]+)</ParameterValue>',o):
            if k in HOUR:put(v,HOUR[k][0],q,HOUR[k][1])
        d=T.setdefault(t,{}).setdefault(S[n]['n'],{})
        for k,x in v.items():d.setdefault(k,x)
    for o in blocks(mx):
        n=tag(o,'stn_name');n=SAME.get(n,n);t=tag(o,'time_obs')[:16]
        if n not in S or t[-1]!='0':continue
        v={}
        for k,(x,g) in TEN.items():put(v,x,tag(o,k),g)
        T.setdefault(t,{}).setdefault(S[n]['n'],{}).update(v)
    for t in list(T): # rain of an hour, wherever all its six steps are known
        B=[T.get((datetime.fromisoformat(t)-timedelta(minutes=10*i)).isoformat()[:16],{}) for i in range(6)]
        for n,d in T[t].items():
            r=[b.get(n,{}).get('r10') for b in B]
            if None not in r:d['r1']=round(sum(r),1)
    top=now.isoformat()[:16];ts=sorted(t for t in T if lim<=t<=top);ns=[s['n'] for s in S.values()];ks=sorted({k for t in ts for d in T[t].values() for k in d})
    w=lambda v:'' if v is None else str(int(v)) if v==int(v) else str(v);row=lambda t,k:','.join(w(T[t].get(n,{}).get(k)) for n in ns)
    json.dump({'t':ts,'n':ns,'v':{k:[r if r.strip(',') else '' for r in(row(t,k) for t in ts)] for k in ks}},open(f,'w'),ensure_ascii=False,separators=(',',':'));return len(ts)
def join(H,M,now):
    """hourly records H, with the 10-minute values on top"""
    out=[]
    for k in H:
        s=H[k];v=dict(s['v']);t=s['t'];q=next((M[a] for a in [k]+[a for a,b in SAME.items() if b==k] if a in M),None)
        if q and q[0]>=t:
            fresh=q[1];t=q[0]
            for x in('ws','wd','gust'): # wind from one time only
                if 'ws' in fresh:v.pop(x,None)
            v.update(fresh)
        for a,b in ALSO.items():
            if b==k and a in M:
                for x,y in M[a][1].items():v.setdefault(x,y)
        if datetime.fromisoformat(t)>now-timedelta(hours=3):out.append({'n':s['n'],'c':s['c'],'h':s['h'],'t':t,'v':v})
    return out
def main(out):
    f=f'{out}/obs.json';old={};cache=f'{out}/../obs-hour.json';now=datetime.now(IL).replace(tzinfo=None);H=None;hx=''
    try:H=json.load(open(cache))
    except Exception:pass
    # the hourly file is big (3 MB) and comes out about 25 minutes after the hour: ask for it only when a new one is due
    if not H or now-datetime.fromisoformat(max(s['t'] for s in H.values()))>timedelta(minutes=84):
        try:hx=get('observ.xml');H=hourly(hx);json.dump(H,open(cache,'w'),ensure_ascii=False)
        except Exception as e:
            print('hourly stations not refreshed,',type(e).__name__)
            if not H:raise
    mx=get('imslasthour.xml');S=join(H,ten(mx),now);assert len(S)>40
    json.dump({'t':max(s['t'] for s in S),'h':max(s['t'] for s in H.values()),'s':S},open(f,'w'),ensure_ascii=False,separators=(',',':'));print(len(S),'stations',max(s['t'] for s in S))
    try:print(past(hx,mx,H,now,f'{out}/obs-h.json'),'times back')
    except Exception as e:print('past stations not refreshed,',type(e).__name__)
if __name__=='__main__':main(sys.argv[1])
