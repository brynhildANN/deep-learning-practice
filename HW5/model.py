import torch,math
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

def positions(d):
    p=torch.arange(128)[:,None]
    angle=p*torch.exp(-math.log(10000)*torch.arange(0,d,2)/d)
    return torch.stack((angle.sin(),angle.cos()),-1).flatten(1)

class Translator(nn.Module):
    def __init__(self,kind='trans',d=256,layers=4):
        super().__init__()
        self.kind,self.d=kind,d
        self.emb=nn.Embedding(6000,d,padding_idx=0)
        self.drop=nn.Dropout(.2)
        self.out=nn.Linear(d,6000,bias=False)
        self.register_buffer('pe',positions(d))
        self.register_buffer('future',torch.ones(128,128,dtype=torch.bool).triu(1))
        if kind=='trans':
            self.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,512,.2,batch_first=True),layers,enable_nested_tensor=False)
            self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(d,4,1024,.2,batch_first=True),layers)
        else:
            self.enc=nn.GRU(d,d//2,bidirectional=True,batch_first=True)
            self.dec=nn.GRU(d,d,batch_first=True)
            self.mix=nn.Linear(2*d,d)
        for w in self.parameters():
            if w.ndim>1: nn.init.xavier_uniform_(w)
        nn.init.normal_(self.emb.weight,std=d**-.5)
        with torch.no_grad():self.emb.weight[0].zero_()
    def embed(self,x):
        return self.drop(self.emb(x)*math.sqrt(self.d)+self.pe[:x.size(1)])
    def encode(self,x):
        pad=x.eq(0)
        if self.kind=='trans':return self.enc(self.embed(x),src_key_padding_mask=pad),pad,None
        packed=pack_padded_sequence(self.emb(x),(~pad).sum(1).cpu(),batch_first=True,enforce_sorted=False)
        mem,h=self.enc(packed)
        return pad_packed_sequence(mem,batch_first=True)[0],pad,h.transpose(0,1).reshape(len(x),-1)
    def decode(self,y,state):
        # memory [B,S,D]，目标前缀 [B,T]，返回 [B,T,D]
        mem,pad,h=state
        if self.kind=='trans':
            t=y.size(1)
            return self.dec(self.embed(y),mem,tgt_mask=self.future[:t,:t],
                tgt_key_padding_mask=y.eq(0),memory_key_padding_mask=pad)
        z,_=self.dec(self.drop(self.emb(y)),h[None].contiguous())
        a=(z@mem.transpose(1,2)).masked_fill(pad[:,None],-torch.inf).softmax(-1)
        return self.mix(torch.cat([z,a@mem],-1)).tanh()
    def forward(self,x,y):
        return self.out(self.decode(y,self.encode(x))) # [B,T,6000]

@torch.no_grad()
def generate(net,x,k=1,limit=64):
    # 每句保留 k 条路径。完成路径只能继续输出 EOS，分数与有效长度冻结
    b=len(x)
    state=tuple(z.repeat_interleave(k,0) if z is not None else None for z in net.encode(x))
    seq=torch.full((b,k,1),2,device=x.device)
    score=torch.full((b,k),-torch.inf,device=x.device)
    score[:,0]=0
    length=torch.zeros_like(score)
    for step in range(limit):
        done=seq[:,:,-1].eq(3)
        z=net.decode(seq.flatten(0,1),state)
        lp=net.out(z[:,-1]).float().log_softmax(-1).view(b,k,-1)
        lp[:,:,:3]=-torch.inf
        lp.masked_fill_(done[:,:,None],-torch.inf)
        lp[:,:,3].masked_fill_(done,0)
        length=length+(~done)
        score,idx=(lp+score[:,:,None]).flatten(1).topk(k)
        parent=idx//6000
        seq=torch.cat([seq.gather(1,parent[:,:,None].expand_as(seq)),(idx%6000)[:,:,None]],2)
        length=length.gather(1,parent)
        if step%5==4 and seq[:,:,-1].eq(3).all():break
    best=(score/((5+length)/6)**.6).argmax(1)
    return seq[torch.arange(b),best,1:].tolist()