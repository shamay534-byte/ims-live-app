# Auto-chunks narration into short on-screen captions aligned to the voice.
import json,re
a=json.load(open('narration_align.json'))
chars,st,en=a['characters'],a['character_start_times_seconds'],a['character_end_times_seconds']
s=''.join(chars)
words=[(m.group(),st[m.start()],en[m.end()-1]) for m in re.finditer(r'\[[^\]]*\]|\S+',s) if not m.group().startswith('[') and m.group()!='–']
REP=[('אלפיים ושלוש עשרה.','2013.'),('שלוש עשרה','13'),('ארבע ארבעים ושלוש','443'),('ארבעים עד שבעים סנטימטר.','\u206640–70\u2069 ס״מ.'),('כביש אחת','כביש 1'),('כאלפיים','כ־2,000')]
def merge(ws):
    out=[];i=0
    while i<len(ws):
        for pat,rp in REP:
            p=pat.split();n=len(p)
            if [w[0] for w in ws[i:i+n]]==p:
                out.append((rp,ws[i][1],ws[i+n-1][2]));i+=n;break
        else: out.append(ws[i]);i+=1
    return out
words=merge(words)
rep=[('שלוש עשרה','13'),('אלפיים ושלוש עשרה','2013'),('כביש אחת','כביש 1'),('ארבע ארבעים ושלוש','443'),('ארבעים עד שבעים סנטימטר','40–70 ס״מ'),('כאלפיים','כ־2,000')]
phr=[];cur=[]
for w in words:
    cur.append(w)
    if re.search(r'[.,:?!…]$',w[0]) or w[0].endswith('...'): phr.append(cur);cur=[]
if cur: phr.append(cur)
caps=[]
for p in phr:
    n=len(p)
    k=max(1,round(n/3.6)) if n>4 else 1
    size=-(-n//k)
    for i in range(0,n,size): caps.append(p[i:i+size])
# merge 1-word leftovers into previous chunk of same phrase is handled by ceil split
out=[]
for c in caps:
    t=' '.join(x[0] for x in c)
    t=re.sub(r'[.,:…]+$','',t).replace('...','').strip()
    out.append(dict(text=t,start=round(c[0][1],2),end=round(c[-1][2]+0.25,2)))
for o in out:
    for x,y in [('שלוש עשרה שנה','13 שנה')]+rep: o['text']=o['text'].replace(x,y)
for k in range(len(out)-1):
    if out[k+1]['start']-out[k]['end']<0.6: out[k]['end']=out[k+1]['start']
json.dump(out,open('captions.json','w'),ensure_ascii=False,indent=0)
for o in out: print(f"{o['start']:6.2f} {o['text']}")
