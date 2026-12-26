"""One refresh of the site's live files (forecast, stations, radar, rain outlook) into a folder: live.py OUT_DIR"""
import base64,io,json,os,subprocess,sys
import numpy as np
from PIL import Image
H=os.path.dirname(os.path.abspath(__file__));OUT=sys.argv[1]
subprocess.run([sys.executable,H+'/../site_live.py',OUT],check=True)
sys.path.insert(0,H)
from rain_alert import clean,mmh,motion,outlook,px
o=json.load(open(OUT+'/radar.json'));T=json.load(open(H+'/places.json'));K=np.load(H+'/clim.npz')['c']/255.
x=[np.array(Image.open(io.BytesIO(base64.b64decode(f))).convert('L')) for f in o['f'][-9:]]
C=[clean(x[i],x[max(0,i-2):i],K)[0] for i in range(len(x))];pts=[px(*c) for c in T.values()]
def job(w):f,_=motion(w);return outlook(w[-1],f,pts)
a,b=job(C[-7:]),job(C[-8:-1]);raw=x[-1]>0
json.dump({'t':o['t'][-1],'noise':round(float((raw&(C[-1]==0)).sum()/max(1,raw.sum())),2),'rain':int((C[-1]>0).sum()),'p':{n:{'c':c} if max(a[0][k].max(),b[0][k].max())<.005 else {'c':c,'p':[int(round(v*100)) for v in a[0][k]],'q':[int(round(v*100)) for v in b[0][k]]} for k,(n,c) in enumerate(T.items())}},open(OUT+'/alerts.json','w'),ensure_ascii=False,separators=(',',':'))
