"""分段续传，校验 Content-Range、总长度和 gzip CRC。"""
import requests,os,time,concurrent.futures,subprocess,sys
os.chdir('HW4')
url='https://github.com/googly-mingto/ML2023HW4/releases/download/data/Dataset.tar.gz.part'
hosts=['https://gh-proxy.com/','https://ghproxy.net/'] if '--mirror' in sys.argv else ['']
os.makedirs('chunks',exist_ok=True)
def fetch(job):
    i,a,b,n=job
    f=f'chunks/{i}-{a:010}'
    if os.path.exists(f) and os.path.getsize(f)==b-a+1:return
    for j in range(12):
        try:
            r=requests.get(hosts[(j+i+a//4000000)%len(hosts)]+url+'a'+'abcd'[i],headers={'Range':f'bytes={a}-{b}'},timeout=(12,45),stream=True)
            with r:
                if r.headers.get('Content-Range')!=f'bytes {a}-{b}/{n}': raise ValueError(r.status_code)
                with open(f+'.tmp','wb') as out:
                    for chunk in r.iter_content(65536):out.write(chunk)
            assert os.path.getsize(f+'.tmp')==b-a+1
            os.replace(f+'.tmp',f)
            print(time.strftime('%T'),f,b-a+1)
            return
        except Exception as e:
            if j%4==0: print('retry',f,type(e).__name__,str(e)[:24])
            time.sleep(2+j)
    raise RuntimeError(f)
jobs=[(i,a,min(a+3999999,n-1),n) for i,n in enumerate([1560784333]*3+[1560784336]) for a in range(0,n,4000000)]
with concurrent.futures.ThreadPoolExecutor(16) as pool:list(pool.map(fetch,jobs))
subprocess.run('cat chunks/[0-3]-?????????? | tar xzf -',shell=True,check=True)
print('extracted',len(os.listdir('Dataset')))