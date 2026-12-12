import json,urllib.request,time,os,re,sys
UA={"User-Agent":"SnowReelResearch/1.0 (educational video credits)"}
meta=json.load(open('photos/meta.json'))
for i,(t,v) in enumerate(sorted(meta.items())):
    v['file']=f"photos/p{i:02d}.jpg"
    if os.path.exists(v['file']) and os.path.getsize(v['file'])>10000: continue
    th=v['thumb']
    if '/thumb/' not in th: url=th
    elif v['w']>1920: url=th.replace('/1600px-','/1920px-')
    else: url=th.replace('/thumb/','/').rsplit('/',1)[0]
    for a in range(6):
        try:
            open(v['file'],'wb').write(urllib.request.urlopen(urllib.request.Request(url,headers=UA),timeout=60).read()); print('ok',v['file'],flush=True); break
        except urllib.error.HTTPError as e:
            print(e.code,url,flush=True); time.sleep(20*(a+1))
    time.sleep(2)
json.dump(meta,open('photos/meta.json','w'),ensure_ascii=False,indent=1)
