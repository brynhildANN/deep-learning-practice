import torch
from torch import nn

class ConformerBlock(nn.Module):
    """Macaron 双半步前馈、MHSA 与局部卷积。用卷积提供顺序信息，不加相对位置偏置。"""
    def __init__(self,d,heads):
        super().__init__()
        def ffn():
            return nn.Sequential(nn.LayerNorm(d),nn.Linear(d,256),nn.SiLU(),
                                 nn.Dropout(.1),nn.Linear(256,d),nn.Dropout(.1))
        self.ff1,self.ff2=ffn(),ffn()
        self.norm=nn.LayerNorm(d)
        self.att=nn.MultiheadAttention(d,heads,dropout=.1,batch_first=True)
        self.drop=nn.Dropout(.1)
        self.pre=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GLU(-1))
        self.conv=nn.Conv1d(d,d,kernel_size=15,padding=7,groups=d)
        self.post=nn.Sequential(nn.LayerNorm(d),nn.SiLU(),nn.Linear(d,d),nn.Dropout(.1))
        self.final=nn.LayerNorm(d)
    def forward(self,x,pad,inspect=False):
        x=x+.5*self.ff1(x)
        z=self.norm(x)
        y,w=self.att(z,z,z,key_padding_mask=pad,need_weights=inspect,average_attn_weights=False)
        x=x+self.drop(y)
        # 避免卷积把无效区域的信息混入有效帧
        z=self.pre(x).masked_fill(pad[:,:,None],0)
        z=self.conv(z.transpose(1,2)).transpose(1,2)
        x=x+self.post(z)
        return self.final(x+.5*self.ff2(x)),w