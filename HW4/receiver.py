"""本地重传缺失的分块，独立 SHA256 核对传输完整性。"""
import sys,hashlib,os,pathlib
folder=pathlib.Path('chunks')
folder.mkdir(exist_ok=True)
while line:=sys.stdin.buffer.readline():
    i,a,n,sha=line.decode().split()
    path=folder/f'{int(i)}-{int(a):010}'
    data=sys.stdin.buffer.read(int(n))
    if hashlib.sha256(data).hexdigest()!=sha:raise ValueError('digest')
    path.with_suffix('.upload').write_bytes(data)
    os.replace(path.with_suffix('.upload'),path)
    print(path,flush=True)