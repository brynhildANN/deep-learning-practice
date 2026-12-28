"""对已完成校验的分段顺序解包，先用部分样本验证训练流程。"""
import os,pathlib,tarfile,time,json,shutil
P=pathlib.Path
os.chdir('HW4')
dest=P('preview/HW4/Dataset')
dest.mkdir(parents=True,exist_ok=True)
class Stream:
    a=0
    def read(self,n):
        path=P(f'chunks/0-{self.a:010}')
        while not path.exists():time.sleep(2)
        self.a+=4000000
        return path.read_bytes()
with tarfile.open(fileobj=Stream(),mode='r|gz',bufsize=4000000) as tf:
    for j,m in enumerate(tf):
        name=P(m.name).name
        if name.startswith('uttr-') and name.endswith('.pt'):
            (dest/name).write_bytes(tf.extractfile(m).read())
        if j%2500==0:print(j,m.name)
        if j>=10000:break
print('waiting for metadata')
while not all(P(f).exists() for f in ['metadata.json','mapping.json']):time.sleep(5)
time.sleep(1)
data=json.load(open('metadata.json'))
files=set(os.listdir(dest))
for k,rows in data['speakers'].items():
    data['speakers'][k]=[r for r in rows if r['feature_path'] in files]
keys=sorted(data['speakers'],key=json.load(open('mapping.json'))['speaker2id'].get)[:24]
print('counts',[len(data['speakers'][k]) for k in keys])
json.dump(data,open(dest/'metadata.json','w'))
shutil.copy('mapping.json',dest)
for name in ['train.py','model.py','dataset.py','inference.py']:shutil.copy(name,dest.parent)
os.chdir('preview')
import subprocess,sys
subprocess.run([sys.executable,'-u','HW4/train.py','24','60','5','A'],check=True)
subprocess.run([sys.executable,'-u','HW4/inference.py','tinyA'],check=True)