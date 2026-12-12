import sys;sys.path.insert(0,"D:\Data_Science\analysis_package\analysis_package\code")
import numpy as np,pandas as pd,json
from stats_lib import *
x=pd.read_excel("/mnt/user-data/uploads/Modified_Accident_Dataset_final.xlsx");x.columns=[c.strip() for c in x.columns]
b=x.drop_duplicates("ID")[["ID","Year","Month","Accident_Intensity","Junction","Traffic_Control","Weather_y","Lighting"]].copy()
b.columns=["ID","year","month","intensity","junction","control","weather","lighting"]
b["junction"]=b.junction.replace({"No Intersection":"No intersection","3-Way/ T junction":"T-junction","4-way":"Four-way","Roundabout":"Roundabout/rail/other","Railway Crossing":"Roundabout/rail/other","Staggered":"Roundabout/rail/other","Others":"Roundabout/rail/other","b":"Roundabout/rail/other","t":"Roundabout/rail/other"})
b["control"]=b.control.replace({"Police & Traffic Signal Controlled":"Police + signal","Traffic Signal Controlled":"Traffic signal","Police Controlled":"Police controlled","Pedestrian Crossing":"Pedestrian crossing","Median Separation":"Median separation"})
mn={m:i+1 for i,m in enumerate(["January","February","March","April","May","June","July","August","September","October","November","December"])}
b["monthn"]=b.month.map(mn)
b["season"]=np.select([b.monthn.isin([11,12,1,2]),b.monthn.isin([3,4,5])],["Winter","Pre-monsoon"],"Monsoon")
order=["Vehicle Collision","Minor Injury","Extensive Injury","Death"];b["sev"]=b.intensity.map({k:i for i,k in enumerate(order)})
b["fatal"]=(b.intensity=="Death").astype(int);b["yr5"]=(b.year-2007)/5
b.to_pickle("B.pkl");R={}
n=len(b);R["n"]=n
R["dist"]={k:int((b.intensity==k).sum()) for k in order}
R["dist_ci"]={k:wilson(int((b.intensity==k).sum()),n) for k in order}
# bivariate
bi=[]
for v in ["weather","lighting","junction","control","season","month","year"]:
    t=pd.crosstab(b[v],b.intensity)[order];r=chi_v(t.values);tf=pd.crosstab(b[v],b.fatal);rf=chi_v(tf.values)
    bi.append(dict(var=v,chi2=r["chi2"],dof=r["dof"],p=r["p"],V=r["V"],V_fatal=rf["V"],p_fatal=rf["p"],pct_lt5=r["pct_lt5"]))
bi=pd.DataFrame(bi);bi["p_holm"]=holm(bi.p.values);bi.to_csv("B_bivariate.csv",index=False);print(bi.round(4).to_string())
# shares
sh={}
for v in ["weather","lighting","junction","control","season","year"]:
    g=b.groupby(v).fatal.agg(["sum","count"]);g["share"]=g["sum"]/g["count"]
    g["lo"],g["hi"]=zip(*[wilson(k,m) for k,m in zip(g["sum"],g["count"])]);sh[v]=g;print("\n",g.round(3).to_string())
pd.to_pickle(sh,"B_shares.pkl")
# trend
yy=b.groupby("year").fatal.agg(["sum","count"]);z,p=ca_trend(yy["sum"],yy["count"],yy.index.values);R["trend"]=(z,p)
print("CA trend fatal share across years z=%.2f p=%.3g"%(z,p),yy.assign(s=yy["sum"]/yy["count"]).round(3).to_string())
# models
spec=dict(weather="Sunny",lighting="Day",junction="No intersection",control="Uncontrolled",season="Winter",yr5=None)
def blocks(drop=None):
    s={k:v for k,v in spec.items() if k!=drop};return design(b,s)
X,nm=design(b,spec);f=logit_fit(X,b.fatal.values,nm);T=or_table(f);T.to_csv("B_logit.csv",index=False);print("\nBINARY LOGIT\n",T.round(3).to_string())
R["logit"]=dict(nag=nagelkerke(f,b.fatal.values),auc=auc(b.fatal.values,f["mu"]),ll=f["ll"],k=f["k"])
lrs=[]
for v in spec:
    X2,n2=blocks(v);f2=logit_fit(X2,b.fatal.values,n2);s,df,p=lr_test(f2,f);lrs.append(dict(block=v,LR=s,df=df,p=p))
lrs=pd.DataFrame(lrs);lrs["p_holm"]=holm(lrs.p.values);lrs.to_csv("B_blockLR.csv",index=False);print(lrs.round(4).to_string())
v=vif(X,nm);R["vif_max"]=max(v.values());print("max VIF",R["vif_max"])
# ordinal
Xo,no=design(b,spec);Xo=Xo[:,1:];no=no[1:];o=ordlogit_fit(Xo,b.sev.values,4)
To=pd.DataFrame(dict(term=no,OR=np.exp(o["b"]),lo=np.exp(o["b"]-1.959964*o["se"]),hi=np.exp(o["b"]+1.959964*o["se"]),p=o["p"]));To.to_csv("B_ordinal.csv",index=False)
print("\nORDINAL (OR>1 = toward more severe)\n",To.round(3).to_string(),o["conv"],o["gnorm"],o["hess_pd"],o["alpha"])
# NOTE: in my parametrisation P(y<=c)=sigmoid(a-Xb); b>0 -> higher categories (more severe). OR=exp(b).
# PO check: cumulative binary logits
cum=[]
for c in range(3):
    yb=(b.sev.values>c).astype(int);fc=logit_fit(*[design(b,spec)[0],yb],design(b,spec)[1]);cum.append(fc["b"][1:])
cum=np.array(cum);po=pd.DataFrame(np.exp(cum.T),index=nm[1:],columns=["P(>=Minor)","P(>=Extensive)","P(Death)"]);po.to_csv("B_PO_check.csv");print("\nPO check (OR for exceedance at each cut)\n",po.round(2).to_string())
# sensitivity
for lab,mask in [("excl2020",b.year!=2020),("2007-2019",b.year<=2019)]:
    bb=b[mask];Xs,ns=design(bb,spec);fs=logit_fit(Xs,bb.fatal.values,ns);print("\nSENS",lab,len(bb));print(or_table(fs).round(2).to_string())
    or_table(fs).to_csv(f"B_sens_{lab}.csv",index=False)
json.dump(R,open("B_R.json","w"),default=float)
