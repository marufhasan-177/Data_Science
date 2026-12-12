import sys;sys.path.insert(0,"D:\Data_Science\analysis_package\analysis_package\code")
import numpy as np,pandas as pd,json
from scipy import stats
from stats_lib import *
a=pd.read_pickle("analysis.pkl").copy();R={}
a["period"]=pd.cut(a.year,[2013,2017,2019,2022,2025],labels=["2014-2017","2018-2019","2020-2022","2023-2025"]).astype(str)
a["dcat"]=pd.cut(a.number_of_deaths,[-1,1,2,1000],labels=["0-1","2","3+"]).astype(str)
a["sev"]=a.dcat.map({"0-1":0,"2":1,"3+":2});a["y3"]=(a.number_of_deaths>=3).astype(int)
a["rain"]=(a.weather=="Rain / precipitation").astype(int)
n=len(a);R["n"]=n;d=a.number_of_deaths
R["deaths"]=dict(mean=d.mean(),median=float(d.median()),q1=float(d.quantile(.25)),q3=float(d.quantile(.75)),max=int(d.max()),total=int(d.sum()))
R["nonfatal"]=(int((d==0).sum()),wilson(int((d==0).sum()),n))
R["dcat"]={k:int((a.dcat==k).sum()) for k in ["0-1","2","3+"]};R["dcat_ci"]={k:wilson(R["dcat"][k],n) for k in R["dcat"]}
print(R)
# bivariate
rows=[];fac={"Bus involved":"v_bus","Truck/lorry/pickup involved":"v_truck","Motorcycle involved":"v_moto","Three-wheeler/van involved":"v_three","Car/microbus involved":"v_car","Collision/cause type":"cause","Weather":"weather","Season":"season","Weekday group":"weekend","Period":"period"}
for lab,c in fac.items():
    t=pd.crosstab(a[c],a.dcat)[["0-1","2","3+"]];r=chi_v(t.values)
    groups=[g.number_of_deaths.values for _,g in a.groupby(c)];kw=stats.kruskal(*groups) if len(groups)>2 else stats.mannwhitneyu(*groups)
    rows.append(dict(factor=lab,chi2=r["chi2"],dof=r["dof"],p=r["p"],V=r["V"],pct_lt5=r["pct_lt5"],kw_stat=kw[0],kw_p=kw[1]))
bi=pd.DataFrame(rows);bi["p_holm"]=holm(bi.p.values);bi.to_csv("A_bivariate.csv",index=False);print(bi.round(4).to_string())
sh={}
for c in ["v_bus","v_truck","v_moto","v_three","v_car","cause","weather","season","weekend","period"]:
    g=a.groupby(c).y3.agg(["sum","count"]);g["share"]=g["sum"]/g["count"];g["lo"],g["hi"]=zip(*[wilson(k,m) for k,m in zip(g["sum"],g["count"])])
    g["median_deaths"]=a.groupby(c).number_of_deaths.median();sh[c]=g;print("\n",c);print(g.round(3).to_string())
pd.to_pickle(sh,"A_shares.pkl")
# adjusted models
spec=dict(v_bus=None,v_truck=None,v_moto=None,v_three=None,v_car=None,cause="Other collision",weather="Clear / cloudy",season="Winter (Nov-Feb)",weekend="Sun-Thu",period="2014-2017")
X,nm=design(a,spec);f=logit_fit(X,a.y3.values,nm);T=or_table(f);T.to_csv("A_logit.csv",index=False);print("\nLOGIT >=3 deaths\n",T.round(3).to_string())
R["logit"]=dict(nag=nagelkerke(f,a.y3.values),auc=auc(a.y3.values,f["mu"]),k=f["k"],ll=f["ll"]);R["vif_max"]=max(vif(X,nm).values())
lr=[]
groups={"vehicle":["v_bus","v_truck","v_moto","v_three","v_car"],"cause":["cause"],"weather":["weather"],"season":["season"],"weekend":["weekend"],"period":["period"]}
for g,vs in groups.items():
    s2={k:v for k,v in spec.items() if k not in vs};X2,n2=design(a,s2);f2=logit_fit(X2,a.y3.values,n2);s,df,p=lr_test(f2,f);lr.append(dict(block=g,LR=s,df=df,p=p))
lr=pd.DataFrame(lr);lr["p_holm"]=holm(lr.p.values);lr.to_csv("A_blockLR.csv",index=False);print(lr.round(4).to_string())
# ordinal
Xo=X[:,1:];o=ordlogit_fit(Xo,a.sev.values,3);To=pd.DataFrame(dict(term=nm[1:],OR=np.exp(o["b"]),lo=np.exp(o["b"]-1.959964*o["se"]),hi=np.exp(o["b"]+1.959964*o["se"]),p=o["p"]));To.to_csv("A_ordinal.csv",index=False)
print("\nORDINAL\n",To.round(3).to_string(),o["gnorm"],o["hess_pd"]);R["ord_diag"]=(o["gnorm"],o["hess_pd"])
cum=[]
for c in range(2):
    yb=(a.sev.values>c).astype(int);cum.append(logit_fit(X,yb,nm)["b"][1:])
po=pd.DataFrame(np.exp(np.array(cum).T),index=nm[1:],columns=["P(>=2 deaths)","P(>=3 deaths)"]);po.to_csv("A_PO_check.csv");print(po.round(2).to_string())
# with division (complete cases)
c=a[a.division.notna()].copy();R["n_div"]=len(c)
spec2=dict(spec,division="Dhaka");X2,n2=design(c,spec2);f2=logit_fit(X2,c.y3.values,n2);T2=or_table(f2);T2.to_csv("A_logit_div.csv",index=False)
Xb,nb=design(c,spec);fb=logit_fit(Xb,c.y3.values,nb);s,df,p=lr_test(fb,f2);R["div_LR"]=(s,df,p);print("\nWith division: LR",s,df,p);print(T2[T2.term.str.startswith("division")].round(3).to_string())
# E5 division descriptives
t=pd.crosstab(c.division,c.dcat)[["0-1","2","3+"]];R["div_chi"]=chi_v(t.values);g=c.groupby("division").y3.agg(["sum","count"]);g["share"]=g["sum"]/g["count"];g["lo"],g["hi"]=zip(*[wilson(k,m) for k,m in zip(g["sum"],g["count"])]);g["med"]=c.groupby("division").number_of_deaths.median()
kw=stats.kruskal(*[x.number_of_deaths.values for _,x in c.groupby("division")]);R["div_kw"]=kw;g.to_csv("A_division.csv");print(g.round(3).to_string(),R["div_chi"],kw)
# interactions with division
inter=[]
for fv in ["v_bus","v_moto","v_truck","rain"]:
    base=dict(spec);
    if fv=="rain":
        base={k:v for k,v in base.items() if k!="weather"}; base["rain"]=None
    Xs,ns=design(c,dict(base,division="Dhaka"));fs=logit_fit(Xs,c.y3.values,ns)
    dv=pd.get_dummies(c.division).drop(columns="Dhaka").astype(float);cols=[Xs]+[ (c[fv].values.astype(float)*dv[k].values)[:,None] for k in dv.columns]
    Xi=np.hstack(cols);fi=logit_fit(Xi,c.y3.values,ns+[f"{fv}x{k}" for k in dv.columns]);s,df,p=lr_test(fs,fi)
    # stratum ORs
    ors=[];vs=[];lab=[]
    for dname,gdf in c.groupby("division"):
        tb=pd.crosstab(gdf[fv],gdf.y3).reindex(index=[0,1],columns=[0,1],fill_value=0).values+0.5
        orr=(tb[1,1]*tb[0,0])/(tb[1,0]*tb[0,1]);v=(1/tb).sum();ors.append(np.log(orr));vs.append(v);lab.append(dname)
    ors=np.array(ors);w=1/np.array(vs);pooled=(w*ors).sum()/w.sum();Q=(w*(ors-pooled)**2).sum();I2=max(0,(Q-(len(ors)-1))/Q)*100
    inter.append(dict(factor=fv,LR=s,df=df,p=p,Q=Q,Q_p=stats.chi2.sf(Q,len(ors)-1),I2=I2))
    pd.DataFrame(dict(division=lab,logOR=ors,OR=np.exp(ors),se=np.sqrt(vs))).to_csv(f"A_strat_{fv}.csv",index=False)
inter=pd.DataFrame(inter);inter["p_bh"]=bh(inter.p.values);inter.to_csv("A_interactions.csv",index=False);print(inter.round(4).to_string())
# temporal
yy=a.groupby("year").y3.agg(["sum","count"]);z,p=ca_trend(yy["sum"],yy["count"],yy.index.values);R["trend"]=(z,p);print("trend",z,p);yy["share"]=yy["sum"]/yy["count"];yy.to_csv("A_year.csv");print(yy.round(3).to_string())
mm=a.groupby("monthn").y3.agg(["sum","count"]);mm["share"]=mm["sum"]/mm["count"];mm.to_csv("A_month.csv");R["month_chi"]=chi_v(pd.crosstab(a.monthn,a.y3).values)
# sensitivity: excl missing vehicle info / restrict 2018-2022
for lab,mask in [("veh_known",a.veh_known==1),("2018-2022",a.year.between(2018,2022))]:
    s_=a[mask];sp=dict(spec)
    if lab=="2018-2022": sp["period"]="2018-2019"
    Xs,ns=design(s_,sp);fs=logit_fit(Xs,s_.y3.values,ns);or_table(fs).to_csv(f"A_sens_{lab}.csv",index=False);print("\nSENS",lab,len(s_));print(or_table(fs).round(2).to_string())
a.to_pickle("A.pkl");json.dump(R,open("A_R.json","w"),default=float)
