import torch,random,json,time,sys,os,math
from pathlib import Path
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from sacrebleu.metrics import BLEU
import sentencepiece as sp
from model import Translator,generate
torch.set_num_threads(4)
torch.backends.mha.set_fastpath_enabled(False)
torch.backends.cuda.matmul.allow_tf32=True
def batch(rows):
    return [pad_sequence([torch.tensor(r[i]) for r in rows],batch_first=True).cuda() for i in [4,5]]
def read(name):return json.load(open(name+'.json'))
def save(name,data):json.dump(data,open(name+'.json','w'),ensure_ascii=False)
def translate(model,data,k):
    model.eval()
    tok=sp.SentencePieceProcessor(model_file='sp.model')
    metric=BLEU(tokenize='zh')
    pred=[]
    start=time.time()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for x,y in DataLoader(data,64,collate_fn=batch):
            for ids in generate(model,x,k):
                ids=ids[:ids.index(3)+1] if 3 in ids else ids
                pred.append([tok.decode(ids),ids])
    secs=time.time()-start
    score=metric.corpus_score([r[0] for r in pred],[[r[3] for r in data]])
    print('beam',k,'seconds',round(secs,2),score,metric.get_signature())
    return score.score,pred,secs
def main(kind,epochs,n,tag,resume):
    torch.manual_seed(42)
    random.seed(42)
    train=read('train')[:n]
    val=read('valid')
    model=Translator(kind).cuda()
    print(tag,len(train),sum(p.numel() for p in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),betas=(.9,.98),eps=1e-9,weight_decay=.001,fused=True)
    lossfn=torch.nn.CrossEntropyLoss(ignore_index=0)
    step=0
    history=[]
    best=-1
    if resume:
        ck=torch.load(tag+'.last',weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step,history,best=ck['state']
        torch.set_rng_state(ck['cpu'])
        torch.cuda.set_rng_state(ck['gpu'])
        random.setstate(ck['rng'])
    with open(tag+'.csv','a' if resume else 'w',buffering=1) as log:
        if not resume:print('step,lr,before,after,loss',file=log)
        for ep in range(len(history)+1,epochs+1):
            start=time.time()
            losses=[]
            for training,rows in [(True,train),(False,val)]:
                model.train(training)
                total=count=0
                if training:
                    rows=rows.copy(); random.shuffle(rows)
                    rows=sorted(rows,key=lambda r:max(len(r[4]),len(r[5]))//8)
                batches=[rows[i:i+128] for i in range(0,len(rows),128)]
                if training:random.shuffle(batches)
                for x,y in DataLoader(batches,batch_size=None,collate_fn=batch):
                    with torch.set_grad_enabled(training),torch.autocast('cuda',dtype=torch.bfloat16):
                        # 右移一位，输入从 BOS 开始，监督信号止于 EOS
                        logits=model(x,y[:,:-1])
                        loss=lossfn(logits.transpose(1,2),y[:,1:])
                    if training:
                        step+=1
                        lr=.00085*min(step/1600,(1600/step)**.5)
                        opt.param_groups[0]['lr']=lr
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        pre=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                        post=torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
                        opt.step()
                        print(step,lr,pre.item(),post.item(),loss.item(),sep=',',file=log)
                        if step%100==1: print(step,'loss',round(loss.item(),3),'lr',lr,'grad',round(pre.item(),3),round(post.item(),3))
                    tokens=y[:,1:].ne(0).sum().item()
                    total+=loss.item()*tokens
                    count+=tokens
                losses.append(total/count)
                if training:trainsec=time.time()-start
            bleu,pred,secs=translate(model,val,1)
            history.append(dict(epoch=ep,train=losses[0],valid=losses[1],bleu=bleu,trainsec=trainsec,seconds=time.time()-start,step=step))
            print(history[-1])
            save(tag+'.epochs',history)
            if bleu>best:
                best=bleu
                torch.save(model.state_dict(),tag+'.pt')
                save(tag+'.valid',pred)
                print('saved',tag+'.pt',pred[0][0])
            torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),state=(step,history,best),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),rng=random.getstate()),tag+'.tmp')
            os.replace(tag+'.tmp',tag+'.last')
if __name__=='__main__':
    os.chdir('HW5')
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],'--resume' in sys.argv)
