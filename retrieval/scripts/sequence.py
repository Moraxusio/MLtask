"""One-layer causal sequence model. Only the last query is needed in one layer."""
import argparse, math, os, time, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Encoder(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.item=nn.Embedding(size+1,64,padding_idx=size)
        self.pos=nn.Embedding(32,64)
        self.layer=nn.TransformerEncoderLayer(64,4,128,.1,batch_first=True)
        self.out=nn.Linear(64,size)

    def forward(self,x,valid):
        if getattr(self,'align',False):
            pos=32-valid.sum(1)[:,None]+torch.arange(32,device=x.device)
            x=x+self.pos(pos.clamp_max(31))
        else:
            x=x+self.pos.weight
        # In one causal layer, representations of earlier positions never feed
        # the last output. Compute that exact row alone (post-norm, ReLU).
        l=self.layer
        a=x[torch.arange(len(x),device=x.device),valid.sum(1)-1][:,None,:]
        h=l.self_attn(a,x,x,key_padding_mask=~valid,need_weights=False)[0]
        r=l.norm1(a+l.dropout1(h))
        r=l.norm2(r+l.dropout2(l.linear2(l.dropout(l.activation(l.linear1(r))))))
        return self.out(r[:,0])

class Inputs:
    def __init__(self,d,device,train):
        C=self.C=len(d['pop'])
        u,off,items=d['u'],d['off'],d['items']
        q=d['q']
        q=q[(d['split'][q]==0)==train]
        self.q=q
        self.device=device
        to=lambda a:torch.as_tensor(a,dtype=torch.long,device=device)
        base=np.searchsorted(u,u)
        self.base=to(base)
        self.off=to(off)
        self.qid=to(q)
        self.pos=torch.arange(32,device=device)
        self.hist=torch.arange(max(off[q+1]-off[base[q]]),device=device)
        self.items=to(np.r_[np.minimum(items,C),C])
        size=np.diff(off)
        # A single padding row represents baskets with no in-catalog items.
        self.width=int(max(size[d['split']==0] if train else size))
        self.widths=torch.arange(self.width,device=device)
        self.end=len(items)

    def batch(self,idx,net):
        c=self.C
        q=self.qid[idx]
        first=self.base[q]
        start=torch.maximum(first,q-31)
        curs=start[:,None]+self.pos
        valid=curs<=q[:,None]
        curs=curs.minimum(q[:,None])
        off=self.off
        if self.width==1:
            x=net.item(self.items[off[curs]])
        else:
            ix=off[curs][:,:,None]+self.widths
            ix.masked_fill_(ix>=off[curs+1][:,:,None],self.end)
            x=F.embedding_bag(self.items[ix].reshape(-1,self.width),net.item.weight,
                              mode='mean',padding_idx=c).view(-1,32,64)
        logits=net(x,valid)
        # Mask all previous items, even those outside the 32-basket input.
        h=off[first][:,None]+self.hist
        h.masked_fill_(h>=off[q+1][:,None],self.end)
        h=self.items[h]
        logits=F.pad(logits,(0,1),value=-torch.inf)
        logits.scatter_(1,h,-torch.inf)
        return logits,q

    def loss(self,idx,net):
        logits,q=self.batch(idx,net)
        y=self.off[q+1][:,None]+self.widths
        y.masked_fill_(y>=self.off[q+2][:,None],self.end)
        target=self.items[y]
        ll=F.log_softmax(logits,1).gather(1,target)
        return -(ll.masked_fill(target==self.C,0).sum(1)/(target!=self.C).sum(1)).mean()

def run(stem,seed,device,epochs=16):
    d=dict(np.load('data/'+stem.replace('_align','')+'.npz'))
    label=stem+'_'+str(seed)
    ck=Path('private')/(label.replace('_full','')+'.pt')
    torch.manual_seed(seed)
    net=Encoder(len(d['pop'])).to(device)
    net.align='_align' in stem
    stats=dict(align=net.align,device=torch.cuda.get_device_name(device) if 'cuda' in device else 'CPU',
               torch=torch.__version__,seed=seed,params=sum(p.numel() for p in net.parameters()),
               epochs=epochs)
    if not ck.exists():
        assert '_full' not in stem
        data=Inputs(d,device,True)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
        log=[]
        begin=time.perf_counter()
        for ep in range(epochs):
            lr=.0004+.0008*(1+math.cos(math.pi*ep/max(1,epochs-1)))
            opt.param_groups[0]['lr']=lr
            loss_sum=torch.zeros((),device=device)
            for idx in torch.randperm(len(data.q),device=device).split(512):
                opt.zero_grad(set_to_none=True)
                loss=data.loss(idx,net)
                loss.backward()
                opt.step()
                loss_sum+=loss.detach()*len(idx)
            v=loss_sum.item()/len(data.q)
            assert math.isfinite(v)
            log.append(dict(epoch=ep+1,lr=lr,ce=v,seconds=time.perf_counter()-begin))
            print(label,log[-1],flush=True)
        stats.update(train_seconds=log[-1]['seconds'],trace=log)
        Path(f'results/sequence_{label}.json').write_text(json.dumps(stats,indent=2))
        torch.save(net.state_dict(),ck)
        del data,opt
    else:
        net.load_state_dict(torch.load(ck,weights_only=True,map_location=device))
    data=Inputs(d,device,False)
    net.eval()
    predictions=[]
    with torch.inference_mode():
        for idx in (batch for s in [False,True] for batch in
                    torch.as_tensor(np.flatnonzero((d['split'][data.q]==3)==s),device=device).split(512)
                    if len(batch)):
            logits,q=data.batch(idx,net)
            predictions.append(logits[:,:data.C].topk(100).indices.cpu().numpy().astype('i'))
    A=np.vstack(predictions)
    if '_full' in stem:
        orig=np.load('private/'+label.replace('_full','')+'.npy')
        print('A prefix disagreements',np.sum(A[:len(orig)]!=orig),flush=True)
        assert np.array_equal(A[:len(orig)],orig)
    np.save('private/'+label+'.npy',A)
    print(label,'done',A.shape,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('jobs',nargs='+',help='cohort:seed')
    ap.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu')
    a=ap.parse_args()
    for job in a.jobs:
        stem,seed=job.split(':')
        run(stem,int(seed),a.device)
