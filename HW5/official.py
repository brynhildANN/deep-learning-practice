"""只对官方 test.en 预测，test.zh 为占位符，不作参考评分。"""
from train import *
import re,unicodedata
def clean(s):
    s=unicodedata.normalize('NFKC',s)
    return ' '.join(re.sub(r'\([^()]*\)|[\u200b\ufeff]','',s).split())
lines=open('HW5/test.en').read().splitlines()
os.chdir('expanded/HW5')
m=Translator().cuda()
m.load_state_dict(torch.load('T.pt',weights_only=True))
m.eval()
tok=sp.SentencePieceProcessor(model_file='sp.model')
scores=read('T.scores')
k=max([1,3,5],key=lambda n:scores['valid'+str(n)][0])
src=[tok.encode(clean(x)) for x in lines]
print('official',len(lines),'beam',k,'over 127',sum(len(x)>127 for x in src))
# 正弦位置表无学习参数。保留原表，并为长英语输入补上相同频率的行。
limit=max(map(len,src))+1
if limit>len(m.pe):
    a=torch.arange(limit)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,m.d,2)/m.d)
    pe=torch.stack((a.sin(),a.cos()),-1).flatten(1)
    torch.testing.assert_close(pe[:len(m.pe)],m.pe.cpu())
    m.pe=pe.cuda()
print('source capacity',limit,'truncated',0)
rows=[[None,None,None,None,x+[3],[2,3]] for x in src]
start=time.time()
with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16),open('official.txt','w') as out:
    for x,_ in DataLoader(rows,64,collate_fn=batch):
        for ids in generate(m,x,k):
            print(tok.decode(ids[:ids.index(3)] if 3 in ids else ids),file=out)
print('seconds',time.time()-start)
assert len(open('official.txt').read().splitlines())==len(src)