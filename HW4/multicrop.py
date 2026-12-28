"""只对已冻结的最佳权重比较中心窗与全段分窗，不再调参。"""
from train import *
import csv
from dataset import root
from torch.nn.utils.rnn import pad_sequence
os.chdir('HW4')
tag=open('best.txt').read().strip()
ck=torch.load(tag+'.pt',weights_only=True)
keys,_,val=split(600,100000)
net=Speaker(len(keys),*ck['args']).cuda()
net.load_state_dict(ck['weights'])
net.eval()
torch.set_num_threads(4)
torch.backends.mha.set_fastpath_enabled(False)
def test():
    for r in json.load(open(root/'testdata.json'))['utterances']:
        path=r['feature_path']
        yield path,-1,0
class Windows(Speech):
    def __getitem__(self,i):
        path,label,_=self.rows[i]
        x=torch.load(root/path,weights_only=True).float()
        # 每 128 帧一窗，尾部不足 128 则移至结尾。短录音补零并传入有效长度
        starts=list(range(0,max(len(x)-127,1),128))
        if starts[-1]+128<len(x):starts.append(len(x)-128)
        windows=[x[j:j+128] for j in starts]
        return windows
def collate(items):
    windows=[w for group in items for w in group]
    x=pad_sequence(windows,batch_first=True)
    x=torch.nn.functional.pad(x,(0,0,0,128-x.shape[1]))
    return x,torch.tensor([len(w) for w in windows]),[len(group) for group in items]
for split,rows in [('valid',val),('official',list(test()))]:
    pred=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for x,n,sizes in DataLoader(Windows(rows),48,num_workers=3,collate_fn=collate):
            logits=net(x.cuda(),torch.arange(128,device='cuda')>=n.cuda()[:,None]).float()
            pred.extend(torch.stack([z.mean(0) for z in logits.split(sizes)]).argmax(1).tolist())
    print(tag,split,len(rows),sum(r[1]==p for r,p in zip(rows,pred))/len(rows) if split=='valid' else 'no labels')
    with open('multicrop.'+split+'.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['Id','Category'])
        for r,y in zip(rows,pred):writer.writerow([r[0],keys[y]])