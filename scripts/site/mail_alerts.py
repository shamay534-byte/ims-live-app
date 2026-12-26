"""Email before rain reaches a place. Run after live.py, once per refresh:

  python3 mail_alerts.py OUT_DIR STATE_FILE [--test] [--dry]

Settings come from the environment only, because this repository and its logs are public:
  ALERT_PLACES        name:lon:lat:minutes, several separated by ;
  GMAIL_USER          the address that sends and receives
  GMAIL_APP_PASSWORD  a Google app password
Nothing about the places or the address is ever printed.

The state of each place is worked out again from the last hours of radar, so a restart neither forgets
an alert nor repeats it. STATE_FILE only saves work between refreshes and remembers the last scan handled."""
import base64,hashlib,io,json,os,pickle,smtplib,sys
from datetime import datetime,timedelta
from email.message import EmailMessage
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H)
from rain_alert import Tracker,clean,mmh,motion,outlook,px
HOURS=3;AGAIN=45;AHEAD=30;OLD=25 # minutes: dry gap before a new alert, extra look-ahead (median real warning 18 min for 20 asked, on 8 archive storms), too old to be worth sending
ts=lambda s:datetime.strptime(s,'%Y%m%d%H%M')
how=lambda m:'גשם קל' if m<1.5 else 'גשם בינוני' if m<6 else 'גשם חזק'
def places():
    o=[]
    for q in os.environ.get('ALERT_PLACES','').replace('\n',';').split(';'):
        if q.strip():
            n,lo,la,m=q.strip().rsplit(':',3);lo,la,m=float(lo),float(la),int(m)
            if not(31.8<lo<37.8 and 29.5<la<34.5 and 5<=m<=60):raise ValueError('place')
            o.append((n.strip(),lo,la,m))
    return o
def mail(subject,body):
    u=os.environ['GMAIL_USER'].strip();m=EmailMessage();m['From']=m['To']=u;m['Subject']=subject;m.set_content(body)
    with smtplib.SMTP_SSL(os.environ.get('SMTP_HOST','smtp.gmail.com'),465,timeout=30) as s:s.login(u,os.environ['GMAIL_APP_PASSWORD'].replace(' ',''));s.send_message(m)
def due(radar,PL,state,now):
    """-> (alerts [(place index, scan, minutes from now, clock, mm/h)], new state)"""
    T,F=radar['t'][-(HOURS*12+9):],radar['f'][-(HOURS*12+9):];key=hashlib.sha256(repr(PL).encode()).hexdigest()
    if state.get('key')!=key:state={'key':key,'p':{},'last':T[-2]}
    K=np.load(H+'/clim.npz')['c']/255.;img={};cl={};pts=[px(lo,la) for _,lo,la,_ in PL];P=state['p']
    def im(i):
        if i not in img:img[i]=np.array(Image.open(io.BytesIO(base64.b64decode(F[i]))).convert('L'))
        return img[i]
    def c(i):
        if i not in cl:cl[i]=clean(im(i),[im(j) for j in range(max(0,i-2),i)],K)[0]
        return cl[i]
    for i in range(8,len(T)):
        if T[i] in P:continue
        k=[i] # an unbroken run of scans
        while len(k)<7 and k[0]>0 and ts(T[k[0]])-ts(T[k[0]-1])<=timedelta(minutes=11):k.insert(0,k[0]-1)
        if len(k)<4:P[T[i]]=None;continue
        f,s=motion([c(j) for j in k]);p,l=outlook(c(i),f,pts);P[T[i]]=(np.array(p),np.array(l),s)
    state['p']={t:v for t,v in P.items() if t>=T[0]};out=[]
    for n,(_,_,_,lead) in enumerate(PL):
        # a scan arrives late and two in a row must agree: look that much further ahead
        k=Tracker(lead+AHEAD,again=AGAIN)
        for t in T[8:]:
            v=P.get(t)
            if v is None:k.streak=0;continue
            a=k.feed(v[0][n],v[1][n],v[2])
            if a and t>state['last']:
                at=ts(t)+timedelta(minutes=a['eta']);out.append((n,t,max(0,round((at-now).total_seconds()/300)*5),f'{at:%H:%M}',a['mmh']))
    return out,state
def main():
    out,sf=sys.argv[1:3];dry='--dry' in sys.argv
    if not dry and not all(os.environ.get(k) for k in('ALERT_PLACES','GMAIL_USER','GMAIL_APP_PASSWORD')):print('mail alerts: not set up');return
    PL=places()
    if '--test' in sys.argv:mail('בדיקה: התראות הגשם פועלות','זו בדיקה בלבד, לא מתקרב גשם.\n\nהמערכת עוקבת אחרי: '+', '.join(f'{n} ({m} דקות מראש)' for n,_,_,m in PL));print('mail alerts: test sent')
    now=datetime.now(ZoneInfo('Asia/Jerusalem')).replace(tzinfo=None);radar=json.load(open(out+'/radar.json'))
    try:state=pickle.load(open(sf,'rb'))
    except Exception:state={}
    todo,state=due(radar,PL,state,now);sent=0
    for n,t,eta,at,mm in todo:
        if (now-ts(t)).total_seconds()/60>OLD:continue
        s='ממש עכשיו' if not eta else f'בעוד כ־{eta} דקות'
        if not dry:mail(f'גשם מתקרב ל{PL[n][0]}',f'גשם מתקרב ל{PL[n][0]}: {s} (סביב {at}), {how(mm)}.')
        sent+=1
    state['last']=radar['t'][-1];pickle.dump(state,open(sf,'wb'));print('mail alerts:',len(PL),'places,',sent,'sent') # not reached if a mail failed: tried again next time
if __name__=='__main__':
    try:main()
    except Exception as e:sys.exit(f'mail alerts failed: {type(e).__name__}') # no details: they could hold private settings
