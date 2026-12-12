import json,urllib.request,base64,sys
voice,src,out=sys.argv[1:4]
t=open(src).read()
body={"text":t,"model_id":"eleven_v3","voice_settings":{"stability":0.5,"similarity_boost":0.85}}
req=urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}/with-timestamps?output_format=mp3_44100_128",data=json.dumps(body).encode(),headers={"xi-api-key":"dummy","Content-Type":"application/json"})
try: d=json.load(urllib.request.urlopen(req,timeout=300))
except urllib.error.HTTPError as e: print(e.code,e.read()[:500]);sys.exit(1)
open(out+'.mp3','wb').write(base64.b64decode(d['audio_base64']))
json.dump(d.get('alignment'),open(out+'_align.json','w'),ensure_ascii=False)
