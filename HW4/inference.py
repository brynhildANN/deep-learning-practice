from train import *
from dataset import root
import csv
os.chdir('HW4')
torch.set_num_threads(4)
torch.backends.mha.set_fastpath_enabled(False)
tag=sys.argv[1]
classes,limit=(24,60) if tag.startswith('tiny') else (600,100000)
ck=torch.load(tag+'.pt',weights_only=True)
keys,_,rows=split(classes,limit)
assert keys==ck['keys']
net=Speaker(len(keys),*ck['args']).cuda()
net.load_state_dict(ck['weights'])
net.eval()
pred=[]
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    for x,n,y in DataLoader(Speech(rows),128,collate_fn=pack,num_workers=4):
        x,pad=crop(x.cuda(),n.cuda(),False)
        out=net(x,pad)
        if not pred:
            ref,w=net(x[:1],pad[:1],True)
            print('input, mask, logits, attention',x.shape,pad.shape,out.shape,w.shape)
            print(rows[0],w[0,0].float().sum(-1).mean().item(),'inspect vs normal top1',ref.argmax(1).item(),out[0].argmax().item())
            torch.save(w[0,0].float().cpu(),tag+'.weights')
            # 修改被遮位置验证分类不变性
            masked=pad[:1].clone()
            masked[:,64:]=True
            u=x[:1].clone()
            u[:,64:]=100
            print('masked max delta',(net(u,masked)-net(x[:1],masked)).abs().max().item())
        pred.extend(out.argmax(1).tolist())
with open(tag+'.pred.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['path','label','prediction'])
    for (path,y,n),p in zip(rows,pred):writer.writerow([path,keys[y],keys[p]])
print('best',ck['epoch'],'accuracy',sum(r[1]==p for r,p in zip(rows,pred))/len(rows))
if classes==600 and (root/'testdata.json').exists():
    test=json.load(open('Dataset/testdata.json'))['utterances']
    with open(tag+'.test.csv','w') as f,torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        writer=csv.writer(f)
        writer.writerow(['Id','Category'])
        for r in test:
            x=torch.load(root/r['feature_path'],weights_only=True).float().cuda()
            z,pad=crop(x[None],torch.tensor([len(x)],device='cuda'),False)
            writer.writerow([r['feature_path'],keys[net(z,pad).argmax().item()]])
    print('unlabelled',len(test))