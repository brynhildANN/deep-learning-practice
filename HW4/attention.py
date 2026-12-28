import torch
def demo():
    # 三个位置，每个位置有两个特征
    x=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
    q=x@torch.eye(2)
    k=x@torch.tensor([[1.,1.],[0.,1.]])
    v=x@torch.tensor([[2.,0.],[1.,1.]])
    a=(q@k.T/q.size(-1)**.5).softmax(-1)
    for name,m in zip(['Q','K','V','weights','row sums','context'],[q,k,v,a,a.sum(-1),a@v]):
        print(name,tuple(m.shape),m.tolist() if m.ndim==1 else m)
    assert torch.allclose(a.sum(-1),torch.ones(3))
if __name__=='__main__': demo()