"""训练入口，按说话人分层，固定验证中心片段。"""
import os,json,sys,time,torch
from torch.utils.data import DataLoader
from dataset import Speech,split,pack,crop
from model import Speaker

def cache(rows):
    # 连续缓存完整帧序列。offset 指向每条语音的首帧，避免每轮重复反序列化
    frames=torch.empty(sum(r[2] for r in rows),40,device='cuda')
    offset=0
    for x,n,y in DataLoader(Speech(rows),128,num_workers=4,collate_fn=pack):
        seq=x[torch.arange(x.size(1))[None,:]<n[:,None]]
        frames[offset:offset+len(seq)]=seq.cuda()
        offset+=len(seq)
    length=torch.tensor([r[2] for r in rows],device='cuda')
    label=torch.tensor([r[1] for r in rows],device='cuda')
    return frames,length.cumsum(0)-length,length,label

def batches(data,training,seed,bs=128):
    frames,offset,length,label=data
    rng=torch.Generator(device='cuda').manual_seed(seed)
    order=torch.randperm(len(label),generator=rng,device='cuda') if training else torch.arange(len(label),device='cuda')
    for idx in order.split(bs):
        n=length[idx]
        reach=(n-128).clamp_min(0)
        start=(torch.rand(n.shape,generator=rng,device='cuda')*(reach+1)).long() if training else reach//2
        j=start[:,None]+torch.arange(128,device='cuda')
        pad=j>=n[:,None]
        # 屏蔽越界帧，保留 [B,128,40]
        x=frames[offset[idx,None]+j.masked_fill(pad,0)].masked_fill(pad[:,:,None],0)
        yield x,pad,label[idx]

def run(tag,args,epochs,keys,train,val):
    torch.manual_seed(42)
    net=Speaker(len(keys),*args).cuda()
    count=sum(p.numel() for p in net.parameters())
    print(tag,args,count)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00015)
    lossfn=torch.nn.CrossEntropyLoss()
    hist=[]
    best=-1
    for epoch in range(1,epochs+1):
        start=time.time()
        record=dict(epoch=epoch,lr=opt.param_groups[0]['lr'],params=count)
        for training,data,name in [(True,train,'train'),(False,val,'val')]:
            net.train(training)
            total=correct=0
            for x,pad,y in batches(data,training,42+epoch):
                with torch.set_grad_enabled(training),torch.autocast('cuda',dtype=torch.bfloat16):
                    logits=net(x,pad)
                    loss=lossfn(logits,y)
                if training:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                total+=loss.detach()*len(y)
                correct+=(logits.argmax(1)==y).sum()
            record[name+'loss']=total.item()/len(data[-1])
            record[name+'acc']=correct.item()/len(data[-1])
            if training:record['trainsec']=time.time()-start
        scheduler.step()
        record['sec']=time.time()-start
        print(tag,epoch,*[round(record[k],5) for k in ['trainloss','valloss','trainacc','valacc','sec']])
        hist.append(record)
        if record['valacc']>best:
            best=record['valacc']
            torch.save(dict(weights=net.state_dict(),keys=keys,args=args,epoch=epoch),tag+'.pt')
            print('saved',tag+'.pt',epoch,best)
        json.dump(hist,open(tag+'.json','w'))
if __name__=='__main__':
    os.chdir('HW4')
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    classes,limit,epochs=map(int,sys.argv[1:4])
    keys,train,val=split(classes,limit)
    print('classes train valid',len(keys),len(train),len(val))
    print('cache full sequences')
    a,b=cache(train),cache(val)
    groups={'A':(1,2,False,'mean'),'B':(3,2,False,'mean'),'C':(3,4,False,'mean'),'D':(3,2,True,'mean'),'E':(3,2,False,'weighted'),'F':(3,2,False,'stats'),'G':(3,2,False,'conv')}
    for tag in sys.argv[4]:
        run(('tiny' if classes<600 else '')+tag,groups[tag],epochs,keys,a,b)