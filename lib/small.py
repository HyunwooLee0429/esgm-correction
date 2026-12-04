"""Helpers shared by the example scripts (copied from the original scripts, unchanged):
build (knapsack game as a bimatrix game, from show_small.py / verify_kex.py), nondegenerate (exact
nondegeneracy check, from verify_kex.py), esgm_max (subproblem I keeps only maximizers of CM (18), from
esgm_maxonly.py), esgm_pp (per-player pure test, from g3_check.py)."""
import itertools
from fractions import Fraction as F
import numpy as np
from knap import lrs_eq, exists_eq_with


def build(v,c,w,W):
    I=len(v[0]); v=np.array(v); c=np.array(c); w=np.array(w)
    X=[[np.array(s) for s in itertools.product([0,1],repeat=I) if np.dot(w[p],s)<=W[p]] for p in range(2)]
    A=np.array([[v[0]@x+c[0]@(x*y) for y in X[1]] for x in X[0]],float)
    B=np.array([[v[1]@y+c[1]@(x*y) for y in X[1]] for x in X[0]],float)
    return X,A,B


def nondegenerate(A,B):
    """exact check: no mixed strategy with support K has more than |K| pure best responses"""
    for (P,Q) in [(A.T,'p1'),(B,'p2')]:   # P[k,l]: payoff to responder l against own... rows=mixer strategies
        M=P if Q=='p2' else A.T  # mixer is player1 when responder is player2: payoff B[k,l]
        M = B if Q=='p2' else A.T
        m,n=M.shape
        for k in range(1,m+1):
            for K in itertools.combinations(range(m),k):
                for L in itertools.combinations(range(n),k+1):
                    # solve (M[K,l]-M[K,L0]) x = 0, sum x = 1
                    rows=[[F(int(M[K[a],l]-M[K[a],L[0]])) for a in range(k)] for l in L[1:]]+[[F(1)]*k]
                    rhs=[F(0)]*k+[F(1)]
                    # gaussian elimination for consistency
                    Mx=[r+[b] for r,b in zip(rows,rhs)]
                    R=len(Mx); C=k; piv=0
                    for col in range(C):
                        pr=next((r for r in range(piv,R) if Mx[r][col]!=0),None)
                        if pr is None: continue
                        Mx[piv],Mx[pr]=Mx[pr],Mx[piv]
                        for r in range(R):
                            if r!=piv and Mx[r][col]!=0:
                                f=Mx[r][col]/Mx[piv][col]; Mx[r]=[a-f*b for a,b in zip(Mx[r],Mx[piv])]
                        piv+=1
                    if any(all(a==0 for a in r[:C]) and r[C]!=0 for r in Mx): continue  # inconsistent
                    # consistent: check if some solution is a mixed strategy with L among best responses
                    from scipy.optimize import linprog
                    Ae=np.array([[float(M[K[a],l]-M[K[a],L[0]]) for a in range(k)] for l in L[1:]]+[[1.0]*k])
                    be=np.r_[np.zeros(k),1]
                    others=[l for l in range(n) if l not in L]
                    Au=np.array([[float(M[K[a],l]-M[K[a],L[0]]) for a in range(k)] for l in others]) if others else None
                    res=linprog(np.zeros(k),A_ub=Au,b_ub=np.zeros(len(others)) if others else None,A_eq=Ae,b_eq=be,bounds=[(0,None)]*k)
                    if res.status==0: return False,(Q,K,L)
    return True,None


def esgm_max(A,B,S1,S2,order='fig1',cand='literal'):
    """subproblem I keeps only maximizers of CM (18) (all maximizers, ties included)"""
    S1=set(S1);S2=set(S2)
    while True:
        sub=lrs_eq(A[np.ix_(sorted(S1),sorted(S2))],B[np.ix_(sorted(S1),sorted(S2))]); a1=set();a2=set()
        for x,y in sub:
            yf=np.zeros(A.shape[1]); yf[sorted(S2)]=[float(t) for t in y]; xf=np.zeros(A.shape[0]); xf[sorted(S1)]=[float(t) for t in x]
            u1=A@yf;u2=B.T@xf;v1=xf@u1;v2=u2@yf
            un1=[i for i in range(A.shape[0]) if i not in S1]; un2=[j for j in range(A.shape[1]) if j not in S2]
            if un1:
                mx=max(u1[un1]); a1|={i for i in un1 if u1[i]>=mx-1e-9 and u1[i]>=v1-1e-9}
            if un2:
                mx=max(u2[un2]); a2|={j for j in un2 if u2[j]>=mx-1e-9 and u2[j]>=v2-1e-9}
        if order=='concurrent' or not(a1 or a2):
            for i in range(A.shape[0]):
                for j in range(A.shape[1]):
                    if cand=='literal' and (i in S1 or j in S2): continue
                    if cand=='relaxed' and (i in S1 and j in S2): continue
                    if all(A[i,j]>=A[s,j] for s in S1) and all(B[i,j]>=B[i,s] for s in S2):
                        if i not in S1:a1.add(i)
                        if j not in S2:a2.add(j)
        if not(a1 or a2): return S1,S2
        S1|=a1;S2|=a2


def esgm_pp(A,B,S1,S2):
    """subproblem I (most permissive) + per-player pure test: admit x^p not in S^p if it is a best response among
    S^p u {x^p} to SOME pure strategy of the opponent (over all of X^-p). Stops when nothing is added."""
    S1=set(S1);S2=set(S2);m,n=A.shape
    while True:
        a1={i for i in range(m) if i not in S1 and exists_eq_with(A,B,S1,S2,row=i)}
        a2={j for j in range(n) if j not in S2 and exists_eq_with(A,B,S1,S2,col=j)}
        if not(a1 or a2):
            a1={i for i in range(m) if i not in S1 and any(all(A[i,j]>=A[s,j] for s in S1) for j in range(n))}
            a2={j for j in range(n) if j not in S2 and any(all(B[i,j]>=B[i,s] for s in S2) for i in range(m))}
        if not(a1 or a2): return S1,S2
        S1|=a1;S2|=a2
