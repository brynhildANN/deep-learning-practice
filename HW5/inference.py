from train import *
os.chdir('HW5')
tag=sys.argv[1] if len(sys.argv)>1 else 'T'
m=Translator('rnn' if tag=='R' else 'trans').cuda()
m.load_state_dict(torch.load(tag+'.pt',weights_only=True))
m.eval()
results={}
for split in ('valid','test'):
    data=read(split)
    for k in (1,3,5):
        print(split)
        score,pred,sec=translate(m,data,k)
        results[split+str(k)]=[score,sec]
        save(tag+'.'+split+str(k),pred)
        if k==1: print('sample',data[0][2:4],pred[0])
    save(tag+'.scores',results)
if tag=='T':
    # 提取实际交叉注意力，目标前缀使用参考译文
    i=0
    x,y=batch(read('valid')[i:i+1])
    with torch.no_grad():
        mem,pad,_=m.encode(x)
        h=m.embed(y[:,:-1])
        l=m.dec.layers[0]
        h=l.norm1(h+l.self_attn(h,h,h,attn_mask=m.future[:h.size(1),:h.size(1)],need_weights=False)[0])
        w=l.multihead_attn(h,mem,mem,average_attn_weights=False)[1][0,0]
        print('cross weights',w.shape,w.sum(-1).min().item(),w.sum(-1).max().item())
        save('cross',w.tolist())