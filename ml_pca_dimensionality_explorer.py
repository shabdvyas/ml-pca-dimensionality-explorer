"""Explore PCA via covariance and power iteration, reporting explained variance."""
import math
def mean_cols(X): return [sum(r[j] for r in X)/len(X) for j in range(len(X[0]))]
def covariance(X):
    m=mean_cols(X); d=len(X[0])
    return [[sum((r[i]-m[i])*(r[j]-m[j]) for r in X)/(len(X)-1) for j in range(d)] for i in range(d)],m
def power_iteration(A,iters=200):
    v=[1.0]*len(A)
    for _ in range(iters):
        w=[sum(A[i][j]*v[j] for j in range(len(A))) for i in range(len(A))]
        norm=math.sqrt(sum(x*x for x in w)) or 1; v=[x/norm for x in w]
    lam=sum(v[i]*sum(A[i][j]*v[j] for j in range(len(A))) for i in range(len(A)))
    return lam,v
def pca(X,k=2):
    C,m=covariance(X); comps=[]; A=[row[:] for row in C]; total=sum(C[i][i] for i in range(len(C)))
    for _ in range(k):
        lam,v=power_iteration(A); comps.append((lam,v))
        for i in range(len(A)):
            for j in range(len(A)): A[i][j]-=lam*v[i]*v[j]
    return m,comps,total
def main():
    X=[[2.5,2.4,0.5],[0.5,0.7,0.2],[2.2,2.9,0.6],[1.9,2.2,0.4],[3.1,3.0,0.7],[2.3,2.7,0.5],[2.0,1.6,0.3],[1.0,1.1,0.2],[1.5,1.6,0.3],[1.1,0.9,0.2]]
    m,comps,total=pca(X,2); print("Means",[round(x,2) for x in m])
    for i,(lam,v) in enumerate(comps,1):
        print(f"PC{i} eigenvalue={lam:.3f} explained={lam/total:.1%} loadings={[round(x,3) for x in v]}")
    for row in X[:3]:
        proj=[sum((row[j]-m[j])*v[j] for j in range(len(row))) for _,v in comps]
        print(row,"->",[round(p,3) for p in proj])
if __name__=="__main__": main()
