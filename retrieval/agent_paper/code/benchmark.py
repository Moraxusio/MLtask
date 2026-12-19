"""Single-request CPU microbenchmark. Graph lists are cached. Run S only if actually requested."""
from time import perf_counter_ns
import sys, csv
from evaluate import *
from policy import pred
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from sequence import Encoder,Inputs,torch

@torch.inference_mode()
def bench(ds):
    d,m=session(ds,1729)
    q=query(d)
    train=d['split'][q]==2
    idx=np.flatnonzero(d['split'][q]==3)
    out=dict(np.load(WORK/f'{ds}-1729.npz'))
    trace=dict(np.load(WORK/f'trace-{ds}-1729.npz'))
    model=Agent(subset(m,train),d['u'][q[train]],matrix(out,'y')[:train.sum()])
    model.plan(MAIN)
    # One thread per predict, including the policy and downstream scorer.
    rankers=[lgb.Booster(model_file=str(WORK/f'{ds}-1729-{j}.txt')) for j in range(4)]
    C=len(d['pop'])
    pop=np.zeros(d['items'].max()+1,dtype='f')
    pop[:C]=d['pop']
    torch.set_num_threads(1)
    inp=Inputs(d,'cpu',False)
    net=Encoder(C)
    net.align=True
    net.load_state_dict(torch.load(WORK/f'private/{ds}_align_1729.pt',weights_only=True,map_location='cpu'))
    net.eval()
    zero=np.zeros(1,dtype=int)
    def predict(mdl,x):return mdl.predict(x,num_threads=1)[0]
    def serve(name,j):
        data={k:m[k][j:j+1] for k in ('x','h','hm')}
        def call(b):
            if b==1:
                data.update({k:m[k][j:j+1] for k in ('l','lm','age','extra')})
            else:
                logits,_=inp.batch(torch.tensor([j]),net)
                data['s']=logits[:,:C].topk(K).indices.numpy().astype('i')
        if name=='Agent':
            b=int(np.argmax([0.]+[predict(model.first[k],data['x']) for k in (1,2)]))
            if b:
                call(b)
                if predict(model.cont[b],state(data,b))>MAIN[0]:
                    call(3-b)
                    b=3
        else:
            b=3 if name=='Both' else int(np.argmax([0.]+[predict(model.gain[k],data['x'])-model.cost[k] for k in (1,2,3)]))
            for k in (1,2):
                if b&k:call(k)
        row,ids,_,x=union(data,zero,b,pop)
        score=rankers[b].predict(x,num_threads=1)
        return b,top(row,ids,score,1)[0]
    rng=np.random.default_rng(1729)
    names=['Both','Commit','Agent']
    elapsed=defaultdict(list)
    mismatch=defaultdict(int)
    changes=defaultdict(int)
    for j,row in enumerate(rng.choice(len(idx),2100,replace=False)):
        for name in rng.permutation(names):
            start=perf_counter_ns()
            b,ordered=serve(name,idx[row])
            usec=(perf_counter_ns()-start)*.001
            if j<100:continue
            elapsed[name].append(usec)
            old=trace[name][row]
            mismatch[name]+=int(b!=old)
            changes[name]+=int(not np.array_equal(ordered,out[str(old)][train.sum()+row]))
    with (WORK/f'timing_{ds}-1729.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['dataset','seed','method','n','mean_us','median_us','p95_us','route_mismatch','top10_mismatch'])
        for name in names:
            v=elapsed[name]
            writer.writerow([ds,1729,name,len(v),np.mean(v),np.median(v),np.percentile(v,95),mismatch[name],changes[name]])
if __name__=='__main__':
    for ds in sys.argv[1:]:bench(ds)
