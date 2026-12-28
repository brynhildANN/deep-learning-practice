"""检查语料集合隔离，复算所有解码分数及逐词推理，拒绝日志与代码不一致。"""
import os,sys,re,json,hashlib
from train import *
os.chdir(sys.argv[1] if len(sys.argv)>1 else 'expanded/HW5')
def norm(x):return re.sub(r'\W','',x.lower())
valid,test=read('valid'),read('test')
train=read('train')
for side in (2,3):
    a,b,c=({norm(r[side]) for r in data} for data in (train,valid,test))
    print('side',side,'overlap',len(a&b),len(a&c),len(b&c))
    assert not (a&b or a&c or b&c)
scores=read('T.scores')
for key,(bleu,sec) in scores.items():
    data=read(key[:-1])
    pred=read('T.'+key)
    value=BLEU(tokenize='zh').corpus_score([r[0] for r in pred],[[r[3] for r in data]]).score
    assert abs(value-bleu)<1e-7
    print(key,round(bleu,4),'time',round(sec,3))
t=sp.SentencePieceProcessor(model_file='sp.model')
index=14
ids=read('T.valid1')[index][1]
print('BOS',2,valid[index][2:4])
trace=[]
for j,w in enumerate(ids):
    row=[j+1,w,t.id_to_piece(w),t.decode(ids[:j+1])]
    trace.append(row);print(*row)
save('trace',trace)
print('best',max(read('T.epochs'),key=lambda z:z['bleu']))