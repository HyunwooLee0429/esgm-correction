"""Example 1, Remark 1 and Proposition 2: maximizer-only subproblem I, per-player pure test, corrected
eSGM, 2,000 perturbations by less than 0.05, and 200 instances with added dominated technologies.
Originally knapsack_final/k1p_checks.py."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
import numpy as np, sys
from small import build
from knap import lrs_eq, esgm, supp, exists_eq_with
from esgm_variants import priced
from small import nondegenerate
from small import esgm_pp
v=np.array([[-2,3,2],[2,3,5]]); c=np.array([[9,-7,10],[2,7,-10]])
X,A,B=build(v.tolist(),c.tolist(),[[1,1,1]]*2,[1,1]); E=lrs_eq(A,B)
lab=lambda s:'none' if sum(s)==0 else 't%d'%(list(s).index(1)+1); L=[lab(s) for s in X[0]]
i0=L.index('t2'); j0=L.index('t3')
miss=lambda S1,S2,E: sum(1 for e in E if not(supp(e[0])<=S1 and supp(e[1])<=S2))
# maximizer-only subproblem I
def esgm_max(A,B,S1,S2,order):
    S1=set(S1);S2=set(S2)
    while True:
        sub=lrs_eq(A[np.ix_(sorted(S1),sorted(S2))],B[np.ix_(sorted(S1),sorted(S2))]); a1=set();a2=set()
        for x,y in sub:
            yf=np.zeros(A.shape[1]); yf[sorted(S2)]=[float(t) for t in y]; xf=np.zeros(A.shape[0]); xf[sorted(S1)]=[float(t) for t in x]
            u1=A@yf;u2=B.T@xf;v1=xf@u1;v2=u2@yf
            a1|={i for i in np.flatnonzero(u1>=u1.max()-1e-9) if i not in S1 and u1[i]>=v1-1e-9}
            a2|={j for j in np.flatnonzero(u2>=u2.max()-1e-9) if j not in S2 and u2[j]>=v2-1e-9}
        if order=='concurrent' or not(a1 or a2):
            for i in range(A.shape[0]):
                for j in range(A.shape[1]):
                    if not(i in S1 and j in S2) and all(A[i,j]>=A[s,j] for s in S1) and all(B[i,j]>=B[i,s] for s in S2):
                        if i not in S1:a1.add(i)
                        if j not in S2:a2.add(j)
        if not(a1 or a2): return S1,S2
        S1|=a1;S2|=a2
for o in ['fig1','concurrent']:
    S1,S2=esgm_max(A,B,{i0},{j0},o); print('maximizer-only',o,'missed',miss(S1,S2,E))
S1,S2=esgm_pp(A,B,{i0},{j0}); print('per-player pure test from x_LB: missed',miss(S1,S2,E),[L[i] for i in sorted(S1)])
# corrected
S1={i0};S2={j0}
while True:
    a1={i for i in range(4) if i not in S1 and exists_eq_with(A,B,S1,S2,row=i)}
    a2={j for j in range(4) if j not in S2 and exists_eq_with(A,B,S1,S2,col=j)}
    if not(a1 or a2):
        p1=[i for i in range(4) if i not in S1 and priced(A,S1,i)]; p2=[j for j in range(4) if j not in S2 and priced(B.T,S2,j)]
        if p1:a1.add(p1[0])
        if p2:a2.add(p2[0])
    if not(a1 or a2): break
    S1|=a1;S2|=a2
print('corrected: missed',miss(S1,S2,E),'final',[L[i] for i in sorted(S1)],[L[j] for j in sorted(S2)])
# perturbations +-0.05
rng=np.random.default_rng(11); S=10000; ok=0
for t in range(2000):
    vv=S*v+rng.integers(-499,500,size=(2,3)); cc=S*c+rng.integers(-499,500,size=(2,3))
    X2,A2,B2=build(vv.tolist(),cc.tolist(),[[1,1,1]]*2,[1,1]); E2=lrs_eq(A2,B2)
    i=int(np.argmax([vv[0]@s for s in X2[0]])); j=int(np.argmax([vv[1]@s for s in X2[1]]))
    r=[miss(*esgm(A2,B2,{i},{j},o,cd)[:2],E2) for o in ['fig1','concurrent'] for cd in ['literal','relaxed']]
    ok+= len(E2)==3 and r==[2,2,2,2]
print('perturbations +-0.05: 3 NE and 2 missed under all four variants',ok,'/ 2000')
# extra technologies: v_d + max(c_d,0) < 0 both players, CM-range weights with budget admitting exactly one of t1..t3
bad=0
for t in range(200):
    I=int(rng.integers(4,8)); d=I-3
    vd=rng.integers(-100,-1,size=(2,d)); cd_=np.array([[int(rng.integers(-100,-vd[p,k])) for k in range(d)] for p in range(2)])
    vv=np.c_[10*v,vd]; cc=np.c_[10*c,cd_]
    w=rng.integers(0,101,size=(2,I)); w[:,:3]=rng.integers(40,61,size=(2,3)); W=[int(rng.integers(60,80)),int(rng.integers(60,80))]
    X2,A2,B2=build(vv.tolist(),cc.tolist(),w.tolist(),W); E2=lrs_eq(A2,B2)
    i=int(np.argmax([vv[0]@s for s in X2[0]])); j=int(np.argmax([vv[1]@s for s in X2[1]]))
    r=[miss(*esgm(A2,B2,{i},{j},o,cdd)[:2],E2) for o in ['fig1','concurrent'] for cdd in ['literal','relaxed']]
    if not(len(E2)==3 and r==[2,2,2,2]): bad+=1
print('extra dominated technologies (200 random instances, |I| in 4..7): exceptions',bad)
