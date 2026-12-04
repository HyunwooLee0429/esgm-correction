"""Example 2 (Section 3.2): trace of the eSGM from x_LB with all solutions and with maximizers only in
subproblem I, and the missed equilibria under the four variants.  Originally knapsack_final/trace_k2.py."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
import numpy as np, sys
from small import build
from knap import lrs_eq, esgm, supp, exists_eq_with
from small import esgm_max
from small import nondegenerate
v=[[-5,-3],[3,2]]; c=[[6,5],[-7,7]]
X,A,B=build(v,c,[[1,1]]*2,[1,1]); E=lrs_eq(A,B)
lab=lambda s:'0' if sum(s)==0 else 't%d'%(list(s).index(1)+1); L=[lab(s) for s in X[0]]
print('nondeg',nondegenerate(A,B)[0])
def trace(maxonly):
    S1={L.index('0')};S2={L.index('t1')}
    for it in range(1,10):
        sub=lrs_eq(A[np.ix_(sorted(S1),sorted(S2))],B[np.ix_(sorted(S1),sorted(S2))])
        print('  it',it,'S',[L[i] for i in sorted(S1)],[L[j] for j in sorted(S2)],'Phi_S',[({L[sorted(S1)[i]]:str(x[i]) for i in supp(x)},{L[sorted(S2)[j]]:str(y[j]) for j in supp(y)}) for x,y in sub])
        a1=set();a2=set()
        for x,y in sub:
            yf=np.zeros(3); yf[sorted(S2)]=[float(t) for t in y]; xf=np.zeros(3); xf[sorted(S1)]=[float(t) for t in x]
            u1=A@yf;u2=B.T@xf;v1=xf@u1;v2=u2@yf
            un1=[i for i in range(3) if i not in S1]; un2=[j for j in range(3) if j not in S2]
            print('     payoffs',v1,v2,'u1',dict((L[i],u1[i]) for i in un1),'u2',dict((L[j],u2[j]) for j in un2))
            c1={i for i in un1 if u1[i]>=v1-1e-9}; c2={j for j in un2 if u2[j]>=v2-1e-9}
            if maxonly:
                c1={i for i in c1 if u1[i]>=max(u1[un1])-1e-9}; c2={j for j in c2 if u2[j]>=max(u2[un2])-1e-9}
            a1|=c1;a2|=c2
        print('     subproblem I',[L[i] for i in a1],[L[j] for j in a2])
        if not(a1 or a2):
            cl=[(L[i],L[j]) for i in range(3) for j in range(3) if not(i in S1 or j in S2) and all(A[i,j]>=A[s,j] for s in S1) and all(B[i,j]>=B[i,s] for s in S2)]
            cr=[(L[i],L[j]) for i in range(3) for j in range(3) if not(i in S1 and j in S2) and all(A[i,j]>=A[s,j] for s in S1) and all(B[i,j]>=B[i,s] for s in S2)]
            print('     candidates literal',cl,'relaxed',cr)
            if not cl: break
            for a,b in cl: S1.add(L.index(a)); S2.add(L.index(b))
        else: S1|=a1;S2|=a2
print('all solutions:'); trace(False)
print('maximizers only:'); trace(True)
for o in ['fig1','concurrent']:
    for cd in ['literal','relaxed']:
        S1,S2,_=esgm(A,B,{0},{2},o,cd); T1,T2=esgm_max(A,B,{0},{2},o,cd)
        f=lambda S1,S2:[('pure' if len(supp(e[0]))==1 else 'mixed') for e in E if not(supp(e[0])<=S1 and supp(e[1])<=S2)]
        print(o,cd,'missed (all sol.)',f(S1,S2),'missed (max only)',f(T1,T2))
print('labels',L)
