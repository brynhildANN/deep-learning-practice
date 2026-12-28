import torch,math
from torch import nn
from conformer import ConformerBlock
class Speaker(nn.Module):
    def __init__(self,classes,depth=1,heads=2,pos=False,pool='mean',d=80):
        super().__init__()
        self.stat=pool in ('stats','conv')
        self.conv=pool=='conv'
        self.proj=nn.Linear(40,d)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(d,heads,256,.1,batch_first=True) for _ in range(depth)])
        if self.conv:self.layers=nn.ModuleList(ConformerBlock(d,heads) for _ in range(depth))
        angle=torch.arange(128)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,d,2)/d)
        self.register_buffer('pe',torch.stack([angle.sin(),angle.cos()],-1).flatten(1))
        self.pos=pos
        self.gate=nn.Linear(d,1) if pool=='weighted' else None
        self.cls=nn.Sequential(nn.Linear(d,d),nn.Sigmoid(),nn.Linear(d,classes))
        if self.stat:
            self.cls=nn.Sequential(nn.BatchNorm1d(2*d),nn.Linear(2*d,192),nn.BatchNorm1d(192),
                                   nn.SiLU(),nn.Dropout(.1),nn.Linear(192,classes))
    def forward(self,x,pad,inspect=False):
        z=self.proj(x) # [B,T,40] -> [B,T,80]
        if self.pos:z=z+self.pe[:z.size(1)]
        if self.conv:
            for i,layer in enumerate(self.layers):
                z,weights=layer(z,pad,inspect and i==0)
                if i==0:w=weights
        elif inspect:
            # 取同一前向的第一层注意力，保留各头
            layer=self.layers[0]
            h,w=layer.self_attn(z,z,z,key_padding_mask=pad,need_weights=True,average_attn_weights=False)
            z=layer.norm1(z+layer.dropout1(h))
            z=layer.norm2(z+layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(z))))))
        for layer in ([] if self.conv else self.layers[int(inspect):]):
            z=layer(z,src_key_padding_mask=pad)
        if self.gate is None:
            pooled=z.masked_fill(pad[:,:,None],0).sum(1)/(~pad).sum(1,keepdim=True)
        else:
            a=self.gate(z).squeeze(-1).masked_fill(pad,-torch.inf).softmax(1)
            pooled=(a[:,:,None]*z).sum(1)
        if self.stat:
            # 拼接有效帧均值与标准差，[B,80] → [B,160]
            delta=(z-pooled[:,None]).masked_fill(pad[:,:,None],0)
            std=(delta.square().sum(1)/(~pad).sum(1,keepdim=True)+1e-5).sqrt()
            pooled=torch.cat((pooled,std),dim=-1)
        logits=self.cls(pooled) # [B,C]
        return (logits,w) if inspect else logits