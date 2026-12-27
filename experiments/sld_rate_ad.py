"""Per-Pauli optimal (SLD) two-copy information for bare amplitude damping on the stored copy, n = 1..9.

For each sampled Pauli P this computes chi^2_SLD(D_P ; tau) = sum_ij 2 |D_ij|^2 / (t_i + t_j), the largest classical chi^2 that
ANY measurement tailored to that P can extract from one stored-copy/fresh-copy pair (two-copy term only), and fits its
growth rate per qubit over n = 4..9. This is the heuristic estimate of section 6.3 of docs/threshold_theorem.md
(Monte Carlo over P, not a proof). Run: python experiments/sld_rate_ad.py  (about 5 minutes).
"""
import numpy as np, itertools
rng=np.random.default_rng(1)
def run(g, nmax=9, samples=1500):
    t1=np.array([(1+g)/2,(1-g)/2])
    # per-qubit D_P/.. as 2x2 matrices (D = N(P)/2)
    s=np.sqrt(1-g)
    D={0:np.diag(t1),1:s*np.array([[0,1],[1,0]])/2,2:s*np.array([[0,-1j],[1j,0]])/2,3:(1-g)*np.diag([1,-1])/2}
    out=[]
    for n in range(1,nmax+1):
        t=t1
        for _ in range(n-1): t=np.kron(t,t1)
        den=2/(t[:,None]+t[None,:])
        vals=[]
        for _ in range(samples):
            P=rng.integers(0,4,n)
            A=np.abs(D[P[0]])**2
            for p in P[1:]: A=np.kron(A,np.abs(D[p])**2)
            vals.append(np.log2(np.sum(A*den)))
        out.append((n,np.mean(vals)))
    return out
for g in (0.5,0.55,0.57,0.6):
    r=run(g)
    print(g,[ (n,round(v,3)) for n,v in r], "slopes", [round(r[i+1][1]-r[i][1],3) for i in range(len(r)-1)], "bell", round(np.log2(1-g),3),"half",round(0.5*np.log2((1-g)/(1+g)),3))
print("fits")
for g in (0.5,0.55,0.57,0.6):
    r=run(g); x=np.array([a for a,b in r][3:]); y=np.array([b for a,b in r][3:])
    print(g, round(np.polyfit(x,y,1)[0],3))
