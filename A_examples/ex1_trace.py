"""Example 1 (Section 3.1, Proposition 1, Remark 1(i)): payoff tables, nondegeneracy, the three
equilibria with exact payoffs, x_LB, the trace of the eSGM from x_LB, and for each of the four variants the
singleton initial samples from which an equilibrium is missed (Remark 1(i): 8, 5, 4, 4 of 16).
Originally knapsack_final/kprime.py, called with the parameters of Example 1."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))
import numpy as np
from fractions import Fraction as Fr
from small import build
from knap import lrs_eq, esgm, supp, exists_eq_with
from small import esgm_pp
from small import nondegenerate
import sys
v=[[-2,3,2],[2,3,5]]; c=[[9,-7,10],[2,7,-10]]   # Example 1
I=len(v[0]); X,A,B=build(v,c,[[1]*I]*2,[1,1]); E=lrs_eq(A,B)
lab=lambda s:'none' if sum(s)==0 else 't%d'%(list(s).index(1)+1)
L=[lab(s) for s in X[0]]; print(L); print(A.astype(int)); print(B.astype(int))
print('nondegenerate',nondegenerate(A,B)[0])
for x,y in E:
    print('  NE',{L[i]:str(x[i]) for i in supp(x)},{L[j]:str(y[j]) for j in supp(y)},'payoffs',
          str(sum(x[i]*y[j]*Fr(int(A[i,j])) for i in range(len(L)) for j in range(len(L)))),
          str(sum(x[i]*y[j]*Fr(int(B[i,j])) for i in range(len(L)) for j in range(len(L)))))
i0=int(np.argmax([np.dot(v[0],s) for s in X[0]])); j0=int(np.argmax([np.dot(v[1],s) for s in X[1]]))
print('x_LB',L[i0],L[j0])
# trace, Figure 1 order, relaxed
S1={i0};S2={j0}
for it in range(1,10):
    sub=lrs_eq(A[np.ix_(sorted(S1),sorted(S2))],B[np.ix_(sorted(S1),sorted(S2))])
    print(' it',it,'S',[L[i] for i in sorted(S1)],[L[j] for j in sorted(S2)])
    for x,y in sub: print('    Phi_S',{L[sorted(S1)[i]]:str(x[i]) for i in supp(x)},{L[sorted(S2)[j]]:str(y[j]) for j in supp(y)})
    a1={i for i in range(len(L)) if i not in S1 and exists_eq_with(A,B,S1,S2,row=i)}
    a2={j for j in range(len(L)) if j not in S2 and exists_eq_with(A,B,S1,S2,col=j)}
    print('    subproblem I',[L[i] for i in a1],[L[j] for j in a2])
    if not(a1 or a2):
        cl=[(L[i],L[j]) for i in range(len(L)) for j in range(len(L)) if not(i in S1 and j in S2) and all(A[i,j]>=A[s,j] for s in S1) and all(B[i,j]>=B[i,s] for s in S2)]
        print('    candidates (relaxed)',cl)
        if not cl: break
        for a,b in cl: S1.add(L.index(a)); S2.add(L.index(b))
    else: S1|=a1;S2|=a2
for name in [('fig1','literal'),('fig1','relaxed'),('concurrent','literal'),('concurrent','relaxed')]:
    f=[(L[a],L[b]) for a in range(len(L)) for b in range(len(L)) if any(not(supp(e[0])<=esgm(A,B,{a},{b},*name)[0] and supp(e[1])<=esgm(A,B,{a},{b},*name)[1]) for e in E)]
    print(name,'failing singleton samples',len(f),'of',len(L)**2,f)
