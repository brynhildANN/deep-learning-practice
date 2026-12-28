from dataset import *
from torch.utils.data import DataLoader
import numpy as np,os
os.chdir('HW4')
keys,a,b=split(600,100000)
files=set(os.listdir(root))
assert all(r[0] in files for r in a+b)
test=json.load(open(root/'testdata.json'))['utterances']
assert all(r['feature_path'] in files for r in test)
n=[r[2] for r in a+b]
stats=dict(classes=len(keys),train=len(a),valid=len(b),test=len(test),frames=np.percentile(n,[0,25,50,75,95,100]).tolist(),short=sum(x<128 for x in n),files=len(files),first=b[0])
print(stats)
json.dump(stats,open('stats.json','w'))
rows=sorted(a,key=lambda r:r[2])
example=[rows[0],rows[len(rows)//2],rows[len(rows)//3],rows[-1]]
x,n,y=next(iter(DataLoader(Speech(example),batch_size=4,collate_fn=pack)))
print('pad_sequence',x.shape,'lengths',n.tolist(),'classes',y.tolist())
z,pad=crop(x,n,False)
print('after crop',z.shape,'mask',pad.shape,'valid',(~pad).sum(-1).tolist())
print('shortest, hidden:',pad[0].sum().item())
print('validation 0',b[0],keys[b[0][1]])