"""从项目根目录运行。按两侧规范化文本去重后划分，再拟合共享词表。"""
import random,re,unicodedata,json,sys,os
import sentencepiece as sp
os.chdir('HW5')
n=int(sys.argv[1]) if len(sys.argv)>1 else 60000
def clean(s):
    s=unicodedata.normalize('NFKC',s)
    s=re.sub(r'\([^()]*\)|[\u200b\ufeff]','',s)
    return ' '.join(s.split())
seen=[set(),set()]
rows=[]
for a,b in zip(open('raw.en'),open('raw.zh'),strict=True):
    x,y=clean(a),clean(b)
    if not (2<=len(x.split())<=40 and 2<=len(y)<=75 and .45<=len(y)/len(x.split())<=6): continue
    if not re.search('[a-zA-Z]',x) or not re.search('[一-鿿]',y): continue
    keys=[re.sub(r'\W','',z.lower()) for z in (x,y)]
    if any(k in s for k,s in zip(keys,seen)): continue
    for k,s in zip(keys,seen): s.add(k)
    rows.append([a.strip(),b.strip(),x,y])
random.Random(42).shuffle(rows)
print('filtered',len(rows))
splits={'valid':rows[:256],'test':rows[256:512],'train':rows[512:512+n]}
sp.SentencePieceTrainer.train(sentence_iterator=(z for r in splits['train'] for z in r[2:]),model_prefix='sp',model_type='unigram',vocab_size=6000,character_coverage=.9995,pad_id=0,unk_id=1,bos_id=2,eos_id=3,num_threads=6,shuffle_input_sentence=False,minloglevel=2)
tok=sp.SentencePieceProcessor(model_file='sp.model')
for name,part in splits.items():
    data=[]
    for a,b,x,y in part:
        src=tok.encode(x)+[3]
        tgt=[2]+tok.encode(y)+[3]
        if max(len(src),len(tgt))<=96: data.append([a,b,x,y,src,tgt])
    print(name,len(data))
    json.dump(data,open(name+'.json','w'),ensure_ascii=False)
print(min(data[:100],key=lambda r:abs(len(r[4])-9)))