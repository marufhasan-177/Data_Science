import numpy as np, pandas as pd
from scipy import stats, optimize

def wilson(k,n,z=1.959964):
    if n==0: return (np.nan,np.nan)
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return c-h,c+h

def chi_v(table):
    t=np.asarray(table,float)
    t=t[t.sum(1)>0][:,t.sum(0)>0]
    chi2,p,dof,exp=stats.chi2_contingency(t,correction=False)
    n=t.sum();v=np.sqrt(chi2/(n*(min(t.shape)-1)))
    return dict(chi2=chi2,dof=dof,p=p,V=v,n=int(n),min_exp=exp.min(),pct_lt5=(exp<5).mean())

def holm(ps):
    ps=np.asarray(ps,float);m=len(ps);o=np.argsort(ps);adj=np.empty(m);run=0
    for r,i in enumerate(o):
        run=max(run,(m-r)*ps[i]);adj[i]=min(run,1)
    return adj

def bh(ps):
    ps=np.asarray(ps,float);m=len(ps);o=np.argsort(ps)[::-1];adj=np.empty(m);run=1
    for r,i in enumerate(o):
        k=m-r;run=min(run,ps[i]*m/k);adj[i]=run
    return adj

def logit_fit(X,y,names=None,maxit=100):
    X=np.asarray(X,float);y=np.asarray(y,float);n,k=X.shape
    b=np.zeros(k)
    for _ in range(maxit):
        eta=X@b;mu=1/(1+np.exp(-eta));W=mu*(1-mu)
        H=X.T@(X*W[:,None]);g=X.T@(y-mu)
        step=np.linalg.solve(H,g);b=b+step
        if np.abs(step).max()<1e-10:break
    eta=X@b;mu=1/(1+np.exp(-eta))
    ll=np.sum(y*np.log(np.clip(mu,1e-15,1))+(1-y)*np.log(np.clip(1-mu,1e-15,1)))
    cov=np.linalg.inv(X.T@(X*(mu*(1-mu))[:,None]));se=np.sqrt(np.diag(cov))
    z=b/se;p=2*stats.norm.sf(abs(z))
    return dict(b=b,se=se,z=z,p=p,ll=ll,cov=cov,k=k,n=n,names=names,mu=mu)

def or_table(f,skip_const=True):
    rows=[]
    for i,nm in enumerate(f["names"]):
        if skip_const and nm=="const":continue
        rows.append(dict(term=nm,OR=np.exp(f["b"][i]),lo=np.exp(f["b"][i]-1.959964*f["se"][i]),hi=np.exp(f["b"][i]+1.959964*f["se"][i]),p=f["p"][i]))
    return pd.DataFrame(rows)

def lr_test(f_small,f_big):
    s=2*(f_big["ll"]-f_small["ll"]);df=f_big["k"]-f_small["k"]
    return s,df,stats.chi2.sf(s,df)

def nagelkerke(f,y):
    n=len(y);p=np.mean(y);ll0=n*(p*np.log(p)+(1-p)*np.log(1-p))
    cs=1-np.exp(2*(ll0-f["ll"])/n);mx=1-np.exp(2*ll0/n);return cs/mx

def auc(y,s):
    r=stats.rankdata(s);n1=y.sum();n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)

def vif(X,names):
    out={};X=np.asarray(X,float)
    for j,nm in enumerate(names):
        if nm=="const":continue
        o=[i for i in range(X.shape[1]) if i!=j]
        A=X[:,o];b=np.linalg.lstsq(A,X[:,j],rcond=None)[0];r=X[:,j]-A@b
        r2=1-r.var()/X[:,j].var();out[nm]=1/(1-r2)
    return out

def ordlogit_fit(X,y,K):
    """Proportional-odds: P(y<=c)=sigmoid(a_c - X b); y coded 0..K-1; X without constant."""
    X=np.asarray(X,float);y=np.asarray(y,int);n,p=X.shape
    def unpack(th):
        a=np.empty(K-1);a[0]=th[0]
        for j in range(1,K-1):a[j]=a[j-1]+np.exp(th[j])
        return a,th[K-1:]
    def nll(th):
        a,b=unpack(th);eta=X@b
        cum=1/(1+np.exp(-(a[None,:]-eta[:,None])))
        cum=np.hstack([np.zeros((n,1)),cum,np.ones((n,1))])
        pr=cum[np.arange(n),y+1]-cum[np.arange(n),y]
        return -np.sum(np.log(np.clip(pr,1e-300,None)))
    # start
    cnt=np.bincount(y,minlength=K).cumsum()[:-1]/n
    a0=np.log(cnt/(1-cnt));th0=np.r_[a0[0],np.log(np.maximum(np.diff(a0),1e-3)),np.zeros(p)]
    r=optimize.minimize(nll,th0,method="BFGS",options=dict(gtol=1e-7,maxiter=500))
    th=r.x
    # numerical Hessian on the natural parametrisation
    def nll2(q):
        a=q[:K-1];b=q[K-1:];eta=X@b
        cum=1/(1+np.exp(-(a[None,:]-eta[:,None])));cum=np.hstack([np.zeros((n,1)),cum,np.ones((n,1))])
        pr=cum[np.arange(n),y+1]-cum[np.arange(n),y];return -np.sum(np.log(np.clip(pr,1e-300,None)))
    a,b=unpack(th);q=np.r_[a,b];m=len(q);H=np.zeros((m,m));h=1e-4*np.maximum(1,np.abs(q))
    for i in range(m):
        for j in range(i,m):
            ei=np.zeros(m);ej=np.zeros(m);ei[i]=h[i];ej[j]=h[j]
            H[i,j]=H[j,i]=(nll2(q+ei+ej)-nll2(q+ei-ej)-nll2(q-ei+ej)+nll2(q-ei-ej))/(4*h[i]*h[j])
    g=np.array([(nll2(q+np.eye(m)[i]*h[i])-nll2(q-np.eye(m)[i]*h[i]))/(2*h[i]) for i in range(m)])
    cov=np.linalg.inv(H);se=np.sqrt(np.diag(cov))
    bb=b;sb=se[K-1:];z=bb/sb
    return dict(alpha=a,b=bb,se=sb,p=2*stats.norm.sf(abs(z)),ll=-r.fun,k=len(q),n=n,conv=r.success,gnorm=float(np.abs(g).max()),hess_pd=bool(np.all(np.linalg.eigvalsh(H)>0)))

def ca_trend(k,n,scores):
    """Cochran-Armitage trend test for proportions k/n across ordered groups."""
    k=np.asarray(k,float);n=np.asarray(n,float);s=np.asarray(scores,float)
    N=n.sum();pbar=k.sum()/N
    T=np.sum(s*(k-n*pbar));v=pbar*(1-pbar)*(np.sum(n*s**2)-np.sum(n*s)**2/N)
    z=T/np.sqrt(v);return z,2*stats.norm.sf(abs(z))

def design(df,spec):
    """spec: dict var -> (reference level or None for numeric). returns X,names"""
    cols=[np.ones(len(df))];names=["const"]
    for v,ref in spec.items():
        if ref is None:
            cols.append(df[v].astype(float).values);names.append(v)
        else:
            lv=[l for l in pd.Series(df[v]).astype(str).unique() if l!=ref];lv=sorted(lv)
            for l in lv:
                cols.append((df[v].astype(str)==l).astype(float).values);names.append(f"{v}: {l}")
    return np.column_stack(cols),names
