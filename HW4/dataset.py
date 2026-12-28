import torch,json,random
from pathlib import Path
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
root=Path('Dataset')
def split(classes,limit):
    mapping=json.load(open(root/'mapping.json'))['speaker2id']
    data=json.load(open(root/'metadata.json'))['speakers']
    keys=sorted(data,key=mapping.get)[:classes]
    rng=random.Random(42)
    train,val=[],[]
    for i,key in enumerate(keys):
        rows=data[key].copy()
        rng.shuffle(rows)
        rows=rows[:limit]
        cut=max(1,round(.1*len(rows)))
        for j,r in enumerate(rows):
            (val if j<cut else train).append((r['feature_path'],i,r['mel_len']))
    assert not set(r[0] for r in train)&set(r[0] for r in val)
    return keys,train,val
class Speech(Dataset):
    def __init__(self,rows):self.rows=rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        f,y,n=self.rows[index]
        x=torch.load(root/f,map_location='cpu',weights_only=True).float()
        assert x.shape==(n,40)
        return x,y
def pack(batch):
    features,y=zip(*batch)
    return pad_sequence(features,batch_first=True),torch.tensor([len(x) for x in features]),torch.tensor(y)
def crop(x,length,training):
    # 训练随机起点，验证居中，真实长度不足 128 时右侧补零
    reach=(length-128).clamp_min(0)
    start=(torch.rand_like(reach,dtype=torch.float)*(reach+1)).long() if training else reach//2
    idx=start[:,None]+torch.arange(128,device=x.device)
    pad=idx>=length[:,None]
    return x.gather(1,idx.clamp_max(x.shape[1]-1)[:,:,None].expand(-1,-1,40)).masked_fill(pad[:,:,None],0),pad