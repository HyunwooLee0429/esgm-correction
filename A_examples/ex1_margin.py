"""Example 1, Remark 1(ii): smallest margin of the comparisons that determine the trace, and the trace
under 2,000 perturbations by less than 1/4.  Originally knapsack_final/margin.py."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
import numpy as np, itertools
from small import build
from knap import lrs_eq, esgm, supp
v=np.array([[-1,2,1],[0,1,4]]); c=np.array([[6,-3,6],[3,4,-6]])
X,A,B=build(v.tolist(),c.tolist(),[[1,1,1]]*2,[1,1])
lab=lambda s:'0' if sum(s)==0 else 't%d'%(list(s).index(1)+1); L=[lab(s) for s in X[0]]
ix=lambda n:L.index(n)
# all comparisons that decide the trace: x_LB, and at S1={t2}x{t3} and S2={t2,t3}^2 every comparison in subproblem I
# (pure Phi_S) and, for every profile outside S, CM-21: the largest violation if it fails, all comparisons if it holds
diffs=[]
vals1=sorted([v[0]@s for s in X[0]]); vals2=sorted([v[1]@s for s in X[1]])
diffs+= [vals1[-1]-vals1[-2], vals2[-1]-vals2[-2]]
for (S1,S2,w) in [({ix('t2')},{ix('t3')},(ix('t2'),ix('t3'))),({ix('t2'),ix('t3')},{ix('t2'),ix('t3')},(ix('t3'),ix('t2')))]:
    i,j=w
    diffs+=[A[x,j]-A[i,j] for x in range(4) if x not in S1]+[B[i,y]-B[i,j] for y in range(4) if y not in S2]
    for x in range(4):
        for y in range(4):
            if x in S1 and y in S2: continue
            d=[A[x,y]-A[s,y] for s in S1 if s!=x]+[B[x,y]-B[x,s] for s in S2 if s!=y]
            # a profile that violates CM (21) keeps violating it as long as its largest violation does;
            # a profile that satisfies it keeps satisfying it as long as all its comparisons do
            diffs+=[max(-a for a in d if a<0)] if min(d)<0 else d
# dominance in sampled game of iteration 2: t3 vs t2 for player 1, and player 2 best response to t3
diffs+=[A[ix('t3'),ix('t2')]-A[ix('t2'),ix('t2')],A[ix('t3'),ix('t3')]-A[ix('t2'),ix('t3')],B[ix('t3'),ix('t2')]-B[ix('t3'),ix('t3')]]
print('min |margin| over all decisive comparisons:',min(abs(d) for d in diffs),' zero margins:',sum(1 for d in diffs if d==0))
rng=np.random.default_rng(3); S=10000; same=0; three=0
for t in range(2000):
    vv=S*v+rng.integers(-2499,2500,size=(2,3)); cc=S*c+rng.integers(-2499,2500,size=(2,3))
    X2,A2,B2=build(vv.tolist(),cc.tolist(),[[1,1,1]]*2,[1,1])
    i=int(np.argmax([vv[0]@s for s in X2[0]])); j=int(np.argmax([vv[1]@s for s in X2[1]]))
    ok=True
    for o in ['fig1','concurrent']:
        for cd in ['literal','relaxed']:
            S1,S2,it=esgm(A2,B2,{i},{j},o,cd); ok&= (S1=={ix('t2'),ix('t3')} and S2=={ix('t2'),ix('t3')} and it==2)
    same+=ok; three+= len(lrs_eq(A2,B2))==3
print('perturbation < 1/4: same final sample after 2 iterations (all four variants)',same,'/ 2000; games with 3 NE',three)
