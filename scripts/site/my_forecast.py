"""The owner's own forecast text, for the forecast on the site: my_forecast.py OUT_DIR -> tal.json {t, text}

The text is the one the owner wrote for the public WhatsApp channel. WhatsApp gives no way to read a channel from
outside, so the owner mails it to themselves with the subject "תחזית לאתר" (the button on the site fills it in).
Read: only a mail in the Sent folder, from the owner to the owner alone, with exactly that subject. The newest counts;
"תחזית לאתר: כבוי" takes the text off the site. The text is public by intent; nothing is ever printed.
GMAIL_USER and GMAIL_APP_PASSWORD come from the environment only."""
import imaplib,html,json,os,re,sys
from datetime import datetime
from email import message_from_bytes
from email.header import decode_header,make_header
from email.utils import getaddresses
from zoneinfo import ZoneInfo
KEY='תחזית לאתר';OFF=KEY+': כבוי';DAYS=8
def body(m):
    """plain text of a mail, without a signature or a quoted mail below it"""
    P=[p for p in m.walk() if not p.is_multipart() and p.get_content_disposition()!='attachment'];d=lambda p:p.get_payload(decode=True).decode(p.get_content_charset() or 'utf-8','replace')
    t=next((d(p) for p in P if p.get_content_type()=='text/plain'),None)
    if t is None:
        h=next((d(p) for p in P if p.get_content_type()=='text/html'),'');h=re.sub(r'(?is)<(style|script).*?</\1>','',h);t=html.unescape(re.sub(r'<[^>]+>','',re.sub(r'(?i)<br[^>]*>|</(p|div|li)>','\n',h)))
    t=t.replace('\r','');t=re.split(r'\n-- ?\n|\n(?:נשלח מה|Sent from my )',t)[0]
    return clean(t)
def clean(t):
    t=re.sub(r'[\u200b-\u200f\u202a-\u202e\u2066-\u2069]','',t).replace('\xa0',' ')
    t=re.sub(r'https?://\S+','',t);t=re.sub(r'(?<!\w)([*_~])(\S(?:[^\n]*?\S)?)\1(?!\w)',r'\2',t) # WhatsApp bold, italic, strike
    return re.sub(r'\n{3,}','\n\n','\n'.join(re.sub(r'[ \t]+',' ',l).strip() for l in t.split('\n'))).strip()[:4000]
def mine(m,me):
    """is this a mail from the owner to the owner alone, with the agreed subject?"""
    s=' '.join(str(make_header(decode_header(m['Subject'] or ''))).split());to=[a.lower() for _,a in getaddresses(sum((m.get_all(k,[]) for k in('To','Cc','Bcc')),[]))]
    return s if s in(KEY,OFF) and to and set(to)=={me} else None
def newest(me,pw):
    M=imaplib.IMAP4_SSL(os.environ.get('IMAP_HOST','imap.gmail.com'),timeout=30)
    try:
        M.login(me,pw);box=next(l.decode() for l in M.list()[1] if b'\\Sent' in l);M.select(re.search(r'("[^"]*"|\S+)$',box)[1],readonly=True)
        M.literal=f'subject:"{KEY}" newer_than:{DAYS}d'.encode()
        for u in M.uid('SEARCH','CHARSET','UTF-8','X-GM-RAW')[1][0].split()[::-1][:10]:
            h=M.uid('FETCH',u,'(BODY.PEEK[HEADER.FIELDS (SUBJECT TO CC BCC)])')[1][0][1];s=mine(message_from_bytes(h),me)
            if s==OFF:return None
            if s:
                q=M.uid('FETCH',u,'(INTERNALDATE BODY.PEEK[])')[1][0];t=body(message_from_bytes(q[1]))
                if t:return {'t':datetime.strptime(re.search(r'INTERNALDATE "\s*([^"]+)"',q[0].decode())[1],'%d-%b-%Y %H:%M:%S %z').astimezone(ZoneInfo('Asia/Jerusalem')).strftime('%Y-%m-%dT%H:%M'),'text':t}
    finally:
        try:M.logout()
        except Exception:pass
def main(out):
    u,p=os.environ.get('GMAIL_USER','').strip().lower(),os.environ.get('GMAIL_APP_PASSWORD','').replace(' ','')
    if not u or not p:print('own forecast: not set up');return
    json.dump(newest(u,p) or {},open(out+'/tal.json','w'),ensure_ascii=False,separators=(',',':'));print('own forecast: checked')
if __name__=='__main__':
    try:main(sys.argv[1])
    except Exception as e:sys.exit(f'own forecast failed: {type(e).__name__}') # no details: they could hold private settings
