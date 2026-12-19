"""Stress test a richer response. Same first decisions, same training split and tree capacity."""
import sys, os, csv
from audit import *
from policy import learn
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from sequence import Encoder,Inputs,torch
@torch.inference_mode()
def sequence_confidence(ds,d,m):
    device=os.environ.get('DEVICE','cuda:0' if torch.cuda.is_available() else 'cpu')
    C=len(d['pop'])
    net=Encoder(C).to(device)
    net.align=True
    net.load_state_dict(torch.load(WORK/f'private/{ds}_align_1729.pt',weights_only=True,map_location=device))
    net.eval()
    inp=Inputs(d,device,False)
    scores=[]
    for block in torch.arange(len(inp.q),device=device).split(512):
        logits,_=inp.batch(block,net)
        p=torch.softmax(logits[:,:C],1)
        top=p.topk(K,1).values
        ent=-torch.special.xlogy(p,p).sum(1)
        scores.append(torch.stack([top[:,0],top[:,1],top[:,0]-top[:,1],top[:,:5].sum(1),top.sum(1),ent],1).cpu().numpy())
    return np.vstack(scores)
def extra(mt,b,C):
    i=mt['l' if b==1 else 's']
    common=[(i[:,:5,None]==mt['h'][:,None,:5]).sum((1,2)),(i[:,:10,None]==mt['h'][:,None,:10]).sum((1,2))]
    if b==1:
        v=mt['lm']
        common.extend([v[:,0]-v[:,1],v[:,:5].sum(1),v.sum(1),-(v*np.log(np.maximum(v,1e-20))).sum(1),
                       np.sum(i>=C,axis=1),np.sum(v*(i>=C),axis=1),*mt['age'][:,1:5].T])
    else:
        common.extend(mt['conf'].T)
    return np.column_stack([state(mt,b),*common]).astype('f')
def probe(ds):
    d,m=session(ds,1729)
    m['conf']=sequence_confidence(ds,d,m)
    q=query(d)
    sp=d['split'][q]
    tr,te=sp==2,sp==3
    y=matrix(dict(np.load(WORK/f'{ds}-1729.npz')),'y')
    root=np.load(WORK/f'trace-{ds}-1729.npz')['Stop']
    diff=np.zeros((len(root),2))
    for b in (1,2):
        x=extra(m,b,len(d['pop']))
        g=y[:,3]-y[:,b]
        sel=root==b
        for k,features in enumerate([state(m,0),x]):
            model=learn(features[tr],g[:tr.sum()])
            diff[sel,k]=pred(model,features[te][sel])
    h,f=diff.T
    g=(y[tr.sum():,3]-y[tr.sum():][np.arange(len(root)),root])*(root>0)
    v=np.column_stack([((f>.005).astype(float)-(h>.005))*(g-.005),integral(g,f,h)])
    ci,_=bootstrap(v,d['u'][q[te]])
    with (WORK/f'probe_{ds}-1729.csv').open('w') as out:
        w=csv.writer(out)
        w.writerow(['dataset','seed','contrast','gain','lo','hi'])
        for j,tag in enumerate(['unblind','area']):
            w.writerow([ds,1729,tag,v[:,j].mean(),*ci[j,:2]])
if __name__=='__main__':
    for ds in sys.argv[1:]:probe(ds)
