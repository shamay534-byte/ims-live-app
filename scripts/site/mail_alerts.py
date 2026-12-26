"""Email before rain reaches a place. Run after live.py, once per refresh:

  python3 mail_alerts.py OUT_DIR STATE_FILE [--test] [--dry]

Settings come from the environment only, because this repository and its logs are public:
  GMAIL_USER          the address that sends and receives
  GMAIL_APP_PASSWORD  a Google app password
The place and the notice time are chosen on the site, which opens a mail from the owner to the owner with
the subject "התראות גשם: <town>, <minutes> דקות" (or "התראות גשם: כבוי"). The newest one in the Sent folder counts:
only the owner can put a mail there. No other mail is read.
Nothing about the places or the address is ever printed.

The state of each place is worked out again from the last hours of radar, so a restart neither forgets
an alert nor repeats it. STATE_FILE only saves work between refreshes and remembers the last scan handled."""
import base64,hashlib,imaplib,io,json,os,pickle,re,smtplib,sys,time
from datetime import datetime,timedelta
from email import message_from_bytes
from email.header import decode_header,make_header
from email.message import EmailMessage
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image
H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H)
from rain_alert import Tracker,clean,mmh,motion,outlook,px
HOURS=3;AGAIN=45;AHEAD=30;OLD=25 # minutes: dry gap before a new alert, extra look-ahead (median real warning 18 min for 20 asked, on 8 archive storms), too old to be worth sending
ts=lambda s:datetime.strptime(s,'%Y%m%d%H%M')
how=lambda m:'גשם קל' if m<1.5 else 'גשם בינוני' if m<6 else 'גשם חזק'
KEY='התראות גשם'
def read(subject):
    """subject -> (town, minutes), 'off', or None if it is not a choice"""
    q=re.fullmatch(KEY+r':\s*(.+?)(?:,\s*(\d+) דקות)?\s*',' '.join(subject.split()))
    if not q:return None
    if q[1]=='כבוי':return 'off'
    return (q[1],int(q[2])) if q[2] and 5<=int(q[2])<=90 else None
def choice():
    """-> (mail id, choice, age in seconds) of the newest choice, or None"""
    M=imaplib.IMAP4_SSL(os.environ.get('IMAP_HOST','imap.gmail.com'),timeout=30)
    try:
        M.login(os.environ['GMAIL_USER'].strip(),os.environ['GMAIL_APP_PASSWORD'].replace(' ',''))
        box=next(l.decode() for l in M.list()[1] if b'\\Sent' in l);M.select(re.search(r'("[^"]*"|\S+)$',box)[1],readonly=True)
        M.literal=f'subject:"{KEY}"'.encode();ids=M.uid('SEARCH','CHARSET','UTF-8','X-GM-RAW')[1][0].split()
        for u in ids[::-1][:20]:
            d=M.uid('FETCH',u,'(INTERNALDATE BODY.PEEK[HEADER.FIELDS (SUBJECT)])')[1][0]
            c=read(str(make_header(decode_header(message_from_bytes(d[1])['Subject'] or ''))))
            if c:return u.decode(),c,time.time()-time.mktime(imaplib.Internaldate2tuple(d[0]))
    finally:
        try:M.logout()
        except Exception:pass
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
    out,sf=sys.argv[1:3]
    if not all(os.environ.get(k) for k in('GMAIL_USER','GMAIL_APP_PASSWORD')):print('mail alerts: not set up');return
    try:S=pickle.load(open(sf,'rb'))
    except Exception:S={}
    save=lambda:pickle.dump(S,open(sf,'wb'))
    try:got=choice()
    except Exception as e:
        if 'choice' not in S:raise
        print('mail alerts: choice not read,',type(e).__name__);got=S['choice']
    TOWN=json.load(open(H+'/places.json'));c=got and got[1];PL=[(c[0],*TOWN[c[0]],c[1])] if c and c!='off' and c[0] in TOWN else []
    word=f'{c[0]}, {c[1]} דקות מראש' if PL else 'ההתראות כבויות' if c=='off' else 'היישוב לא נמצא ברשימה' if c else 'עוד לא נבחר יישוב'
    if '--test' in sys.argv:mail('בדיקה: התראות הגשם פועלות','זו בדיקה בלבד, לא מתקרב גשם.\n\nהבחירה כרגע: '+word+'.');print('mail alerts: test sent')
    if got and got[0]!=(S.get('choice') or [''])[0]:
        if S.get('choice') or got[2]<900:mail('ההגדרה נשמרה: '+word,'מעכשיו: '+word+'.') # after a restart an old choice is not confirmed again
    S['choice']=got;save()
    if not PL:print('mail alerts: nothing to watch');return
    now=datetime.now(ZoneInfo('Asia/Jerusalem')).replace(tzinfo=None);radar=json.load(open(out+'/radar.json'));todo,S['due']=due(radar,PL,S.get('due',{}),now);sent=0
    for n,t,eta,at,mm in todo:
        if (now-ts(t)).total_seconds()/60>OLD:continue
        s='ממש עכשיו' if not eta else f'בעוד כ־{eta} דקות'
        mail(f'גשם מתקרב ל{PL[n][0]}',f'גשם מתקרב ל{PL[n][0]}: {s} (סביב {at}), {how(mm)}.');sent+=1
    S['due']['last']=radar['t'][-1];save();print('mail alerts: watching,',sent,'sent') # not reached if a mail failed: tried again next time
if __name__=='__main__':
    try:main()
    except Exception as e:sys.exit(f'mail alerts failed: {type(e).__name__}') # no details: they could hold private settings
