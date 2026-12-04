"""eSGM-PO and eSGM-WM of CM Section 2.4 on Example 1 (knapsack, unit budget).
PO : master keeps only Pareto-optimal equilibria of the sampled game (cuts (43)-(45));
     candidates satisfy (21)-(22) and (40)-(42): for every w in Phi_S some player weakly gains vs w.
WM : master keeps only welfare-maximizing equilibria of the sampled game (objective (47));
     candidates satisfy (21)-(22) and (46): total payoff >= total payoff of every w in Phi_S.
Subproblem I as in the eSGM (all solutions of (19), and maximizer-only variant)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'lib'))

import numpy as np
from fractions import Fraction as Fr
from small import build
from knap import lrs_eq, supp
v=[[-2,3,2],[2,3,5]]; c=[[9,-7,10],[2,7,-10]]
X,A,B=build(v,c,[[1,1,1]]*2,[1,1]); E=lrs_eq(A,B)
lab=lambda s:'t0' if sum(s)==0 else 't%d'%(list(s).index(1)+1); L=[lab(s) for s in X[0]]
def pay(x,y,M): return sum(x[i]*y[j]*Fr(int(M[i,j])) for i in range(len(x)) for j in range(len(y)))
def full(z,S,n):
    f=[Fr(0)]*n
    for k,i in enumerate(sorted(S)): f[i]=z[k]
    return f
def run(mode,S1,S2,order,cand,maxonly=False):
    S1=set(S1);S2=set(S2)
    while True:
        Phi=[(full(x,S1,4),full(y,S2,4)) for x,y in lrs_eq(A[np.ix_(sorted(S1),sorted(S2))],B[np.ix_(sorted(S1),sorted(S2))])]
        P=[(pay(x,y,A),pay(x,y,B)) for x,y in Phi]
        if mode=='PO': keep=[k for k in range(len(Phi)) if not any(P[j][0]>=P[k][0] and P[j][1]>=P[k][1] and P[j]!=P[k] for j in range(len(Phi)))]
        elif mode=='WM':
            mw=max(a+b for a,b in P); keep=[k for k in range(len(Phi)) if P[k][0]+P[k][1]==mw]
        else: keep=list(range(len(Phi)))
        Phi=[Phi[k] for k in keep]; P=[P[k] for k in keep]
        a1=set();a2=set()
        for (x,y),(p1,p2) in zip(Phi,P):
            u1=[sum(y[j]*Fr(int(A[i,j])) for j in range(4)) for i in range(4)]
            u2=[sum(x[i]*Fr(int(B[i,j])) for i in range(4)) for j in range(4)]
            c1=[i for i in range(4) if i not in S1 and u1[i]>=p1]; c2=[j for j in range(4) if j not in S2 and u2[j]>=p2]
            if maxonly:
                if c1: m=max(u1[i] for i in range(4) if i not in S1); c1=[i for i in c1 if u1[i]==m]
                if c2: m=max(u2[j] for j in range(4) if j not in S2); c2=[j for j in c2 if u2[j]==m]
            a1|=set(c1);a2|=set(c2)
        if order=='concurrent' or not(a1 or a2):
            for i in range(4):
                for j in range(4):
                    if cand=='literal' and (i in S1 or j in S2): continue
                    if cand=='relaxed' and (i in S1 and j in S2): continue
                    if not(all(A[i,j]>=A[s,j] for s in S1) and all(B[i,j]>=B[i,s] for s in S2)): continue
                    if mode=='PO' and not all(A[i,j]>=p1 or B[i,j]>=p2 for p1,p2 in P): continue
                    if mode=='WM' and not all(A[i,j]+B[i,j]>=p1+p2 for p1,p2 in P): continue
                    if i not in S1:a1.add(i)
                    if j not in S2:a2.add(j)
        if not(a1 or a2): return Phi,P
        S1|=a1;S2|=a2
allP=[(pay(full(x,range(4),4) if False else list(x),list(y),A),pay(list(x),list(y),B)) for x,y in E]
print('all equilibria payoffs',[(str(a),str(b),str(a+b)) for a,b in allP])
i0=L.index('t2'); j0=L.index('t3')
for mode in ['PO','WM']:
    for order in ['fig1','concurrent']:
        for cand in ['literal','relaxed']:
            for mo in [False,True]:
                Phi,P=run(mode,{i0},{j0},order,cand,mo)
                print(mode,order,cand,'maxonly' if mo else 'allsol','returns',[({L[i]:str(x[i]) for i in range(4) if x[i]},{L[j]:str(y[j]) for j in range(4) if y[j]}) for x,y in Phi],[(str(a),str(b)) for a,b in P])
