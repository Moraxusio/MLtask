"""Two decisions with context-specific stopping. Test responses are indexed only after the first action."""
from rank import fit,state
import numpy as np
PRICES=[(c,c) for c in (0.,.001,.0025,.005,.01,.02,.04)]+[(.001,.01),(.01,.001)]
MAIN=(.005,.005)
def learn(x,y):
    return fit(x,y,n=45,num_leaves=7,min_data_in_leaf=150,lambda_l2=12.,learning_rate=.06)
def pred(model,x):
    return model.predict(x,num_threads=4) if len(x) else np.empty(0)
def subset(m,idx):
    return {k:v[idx] for k,v in m.items()}

def observe(m,b,idx):
    """Response data enter only for the specified, already requested tool."""
    keys=['h','x']+(['l','extra','lm','age'] if b==1 else ['s'] if b==2 else [])
    return state({k:m[k][idx] for k in keys},b)

class Agent:
    def __init__(self,m,users,y):
        self.x=state(m,0)
        self.y=y
        self.gain={b:learn(self.x,y[:,b]-y[:,0]) for b in (1,2,3)}
        self.cont={}
        self.blind={}
        self.oof=np.zeros_like(y)
        folds=users%3
        for b in (1,2):
            improve=y[:,3]-y[:,b]
            self.blind[b]=learn(self.x,improve)
            features=state(m,b)
            self.cont[b]=learn(features,improve)
            for f in range(3):
                val=folds==f
                mdl=learn(features[~val],improve[~val])
                self.oof[val,b]=pred(mdl,features[val])

    def plan(self,prices):
        self.cost=np.array([0.,*prices,sum(prices)])
        self.first={}
        for b in (1,2):
            a=np.where(self.oof[:,b]>self.cost[3-b],3,b)
            backup=self.y[np.arange(len(a)),a]-self.y[:,0]-self.cost[a]
            self.first[b]=learn(self.x,backup)
        self.fixed=int(np.argmax(self.y.mean(0)-self.cost))

    def start(self,x):
        v=np.column_stack([np.zeros(len(x))]+[pred(self.first[b],x) for b in (1,2)])
        return v.argmax(1),v
    def finish(self,m,first,blind=False):
        a=first.copy()
        margin=np.zeros(len(a))
        for b in (1,2):
            use=first==b
            x=observe(m,0 if blind else b,use)
            model=self.blind[b] if blind else self.cont[b]
            margin[use]=pred(model,x)-self.cost[3-b]
            a[use&(margin>0)]=3
        return a,margin

    def replay(self,m):
        x=state(m,0)
        root,value=self.start(x)
        a,margin=self.finish(m,root)
        assert ((root==a)|((a==3)&(root!=0))).all()
        commit=np.column_stack([np.zeros(len(x))]+[pred(self.gain[b],x)-self.cost[b] for b in (1,2,3)])
        greedy=commit[:,:3].argmax(1)
        out={k:np.full(len(x),v,dtype='i') for k,v in
             [('H',0),('L',1),('S',2),('Both',3),('Fixed',self.fixed)]}
        out.update(Commit=commit.argmax(1),Greedy=self.finish(m,greedy)[0],
                   LiveFirst=self.finish(m,out['L'])[0],SeqFirst=self.finish(m,out['S'])[0],
                   Blind=self.finish(m,root,True)[0],Stop=root,Agent=a)
        return out,value,margin
