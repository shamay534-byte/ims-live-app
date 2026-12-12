# Fetch metadata for candidate Commons files, keep Dec-2013 ones, download 1920px versions.
import json,urllib.request,urllib.parse,time,re,html,os,sys
UA={"User-Agent":"SnowReelResearch/1.0 (educational video credits)"}
def get(url):
    for a in range(10):
        try: return urllib.request.urlopen(urllib.request.Request(url,headers=UA),timeout=60).read()
        except Exception as e: print('retry',a,str(e)[:60],flush=True); time.sleep(30*(a+1))
    return None
titles=[l.split(' | ',1)[1].strip() for l in open(sys.argv[1]) if ' | ' in l]
titles+=["File:Snow in the Middle East.jpg","File:איש שלג - פארק בגין - לאחר סערת השלגים בחודש דצמבר 2013.jpg","File:Snow in Jerusalem 13.12.2013 Hayarkon st Nachlaot 2.jpg"]
titles=sorted(set(t for t in titles if not re.search(r'19\d\d|201[0-24-9]',t)))
meta=json.load(open('photos/meta2.json')) if os.path.exists('photos/meta2.json') else {}
todo=[t for t in titles if t not in meta]
for i in range(0,len(todo),25):
    q=urllib.parse.urlencode({"action":"query","titles":"|".join(todo[i:i+25]),"prop":"imageinfo","iiprop":"url|extmetadata|size|mime","iiurlwidth":"1920","format":"json"})
    d=json.loads(get("https://commons.wikimedia.org/w/api.php?"+q))
    for p in d['query']['pages'].values():
        if 'imageinfo' not in p: continue
        ii=p['imageinfo'][0];m=ii['extmetadata']
        c=lambda k: re.sub('<[^>]+>','',html.unescape(m.get(k,{}).get('value',''))).strip()
        meta[p['title']]=dict(thumb=ii.get('thumburl',ii['url']),w=ii['width'],h=ii['height'],artist=c('Artist'),license=c('LicenseShortName'),date=c('DateTimeOriginal') or c('DateTime'),page=ii['descriptionurl'],desc=c('ImageDescription')[:160],mime=ii['mime'])
    json.dump(meta,open('photos/meta2.json','w'),ensure_ascii=False,indent=1); time.sleep(10)
keep={t:v for t,v in meta.items() if '2013-12' in v['date'] or 'Middle East' in t or 'Kerry' in t}
print(len(meta),'meta;',len(keep),'dec2013',flush=True)
for i,(t,v) in enumerate(sorted(keep.items())):
    v['file']=f"photos/q{i:02d}.jpg"
    if not os.path.exists(v['file']):
        b=get(v['thumb'])
        if b and len(b)>10000: open(v['file'],'wb').write(b)
        time.sleep(4)
    print(v['file'],'|',t[5:70],'|',v['date'][:10],'|',v['artist'][:30],'|',v['license'],flush=True)
    json.dump(meta,open('photos/meta2.json','w'),ensure_ascii=False,indent=1)
