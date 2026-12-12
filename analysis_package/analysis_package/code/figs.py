import sys;sys.path.insert(0,"D:\Data_Science\analysis_package\analysis_package\code")
import numpy as np,pandas as pd,matplotlib
matplotlib.use("Agg");import matplotlib.pyplot as plt, matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
from stats_lib import wilson
plt.rcParams.update({"font.family":"DejaVu Serif","font.size":6.5,"axes.linewidth":.5,"axes.spines.top":False,"axes.spines.right":False,"xtick.major.width":.5,"ytick.major.width":.5})
W=3.45;DPI=300;C1="#2f5d8a";C2="#c0662d";GR="#777"
flow=pd.read_csv("flow.csv")
# Fig2 funnel
fig,ax=plt.subplots(figsize=(W,2.3),dpi=DPI)
lab=["Raw rows in final.csv","Road-crash keyword filter","Policy/opinion items removed","Multi-event reports removed","At least one casualty","Unique article URL","Unique date/district/toll/vehicle","Unique title per day"]
vals=flow.n.values[:8] if len(flow)>=8 else flow.n.values
vals=[2867,2072,2043,1955,1945,1584,1482,1464]
ax.barh(range(len(vals))[::-1],vals,color=C1,height=.65)
for i,v in enumerate(vals):ax.text(v+25,len(vals)-1-i,f"{v:,}",va="center",fontsize=6)
ax.set_yticks(range(len(vals))[::-1]);ax.set_yticklabels(lab,fontsize=6);ax.set_xlim(0,3400);ax.set_xlabel("Reports remaining");plt.tight_layout(pad=.3);plt.savefig("f_flow.png");plt.close()
# Fig3 B fatal share by year
sh=pd.read_pickle("B_shares.pkl")["year"]
fig,ax=plt.subplots(figsize=(W,2.1),dpi=DPI)
ax.errorbar(sh.index,sh.share*100,yerr=[(sh.share-sh.lo)*100,(sh.hi-sh.share)*100],fmt="o-",color=C1,ms=3,lw=.8,capsize=1.5,elinewidth=.6)
ax.set_ylim(50,78);ax.set_ylabel("Accidents classed as 'Death' (%)");ax.set_xlabel("Year");ax.set_xticks(range(2007,2022,2));plt.tight_layout(pad=.3);plt.savefig("f_Byear.png");plt.close()
# generic forest
def forest(df,labels,fn,h,xlim=None,title=None):
    df=df.copy();fig,ax=plt.subplots(figsize=(W,h),dpi=DPI);y=np.arange(len(df))[::-1]
    ax.axvline(1,color=GR,lw=.6,ls="--");ax.errorbar(df.OR,y,xerr=[df.OR-df.lo,df.hi-df.OR],fmt="s",color=C1,ms=2.8,lw=.7,capsize=1.2)
    ax.set_yticks(y);ax.set_yticklabels(labels,fontsize=5.8);ax.set_xscale("log");ax.set_xlabel("Odds ratio (95% CI, log scale)")
    if xlim:ax.set_xlim(*xlim)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator());ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter());ax.set_xticks([.25,.5,1,2,4]);ax.set_xticklabels(["0.25","0.5","1","2","4"]);plt.tight_layout(pad=.3);plt.savefig(fn);plt.close()
tb=pd.read_csv("B_logit.csv")
nice={"weather: Foggy":"Weather: foggy (vs sunny)","weather: Overcast":"Weather: overcast","weather: Rainy":"Weather: rainy","lighting: Dawn":"Light: dawn (vs day)","lighting: Dusk":"Light: dusk","lighting: Night":"Light: night","junction: Four-way":"Junction: four-way (vs none)","junction: Roundabout/rail/other":"Junction: roundabout/rail/other","junction: T-junction":"Junction: T-junction","control: Median separation":"Control: median separation (vs none)","control: Pedestrian crossing":"Control: pedestrian crossing","control: Police + signal":"Control: police + signal","control: Police controlled":"Control: police controlled","control: Traffic signal":"Control: traffic signal","season: Monsoon":"Season: monsoon (vs winter)","season: Pre-monsoon":"Season: pre-monsoon","yr5":"Year (per 5 years)"}
forest(tb,[nice[t] for t in tb.term],"f_Bforest.png",3.1,(0.4,1.7))
ta=pd.read_csv("A_logit.csv")
na={"v_bus":"Bus involved","v_truck":"Truck/lorry/pickup involved","v_moto":"Motorcycle involved","v_three":"Three-wheeler/van involved","v_car":"Car/microbus involved","cause: Head-on collision":"Head-on (vs other collision)","cause: Loss of control / run-off / overturn":"Loss of control/overturn","cause: Other / not stated":"Cause not stated","cause: Struck pedestrian / run over":"Struck pedestrian/run over","weather: Fog, dust, other":"Weather: fog/dust/other (vs clear)","weather: Not recorded":"Weather: not recorded","weather: Rain / precipitation":"Weather: rain","season: Monsoon (Jun-Oct)":"Monsoon (vs winter)","season: Pre-monsoon (Mar-May)":"Pre-monsoon","weekend: Fri/Sat":"Friday/Saturday","period: 2018-2019":"2018-19 (vs 2014-17)","period: 2020-2022":"2020-22","period: 2023-2025":"2023-25"}
forest(ta,[na[t] for t in ta.term],"f_Aforest.png",3.2,(0.15,3.6))
# Fig6 divisions
g=pd.read_csv("A_division.csv").sort_values("share")
fig,ax=plt.subplots(figsize=(W,2.1),dpi=DPI);y=np.arange(len(g))
ax.errorbar(g.share*100,y,xerr=[(g.share-g.lo)*100,(g.hi-g.share)*100],fmt="o",color=C2,ms=3,lw=.7,capsize=1.5)
ax.set_yticks(y);ax.set_yticklabels([f"{d} (n={c})" for d,c in zip(g.division,g["count"])],fontsize=6)
tot=0.3924*100;ax.axvline(574/1464*100,color=GR,ls="--",lw=.6);ax.set_xlabel("Reports with ≥3 deaths (%), 95% CI");plt.tight_layout(pad=.3);plt.savefig("f_div.png");plt.close()
# Fig7 A coverage by year + share
y=pd.read_csv("A_year.csv")
fig,ax=plt.subplots(figsize=(W,2.0),dpi=DPI);ax.bar(y.year,y["count"],color=C1,width=.7);ax.set_ylabel("Reports in cleaned set");ax.set_xlabel("Publication year");ax.set_xticks(range(2014,2026,2));plt.tight_layout(pad=.3);plt.savefig("f_Ayear.png");plt.close()
# Fig: workflow update
steps=[("1. Two public data sources","A: news-based reports (final.csv), B: ARI-derived records (Excel)","#e8f0fa"),
("2. Audit","structure, duplicates, internal consistency,\nuniform-variable and join checks","#fdf0e0"),
("3. Decision","B: keep one row per ID, drop appended columns;\nA: keep road-crash casualty reports","#fdf0e0"),
("4. Cleaning","keyword filters, de-duplication,\ndistrict→division, category coding","#e6f4ea"),
("5. Statistical analysis","chi-square + Cramér's V, Kruskal–Wallis, trend test;\nbinary and ordinal logistic regression","#efe8f7"),
("6. Checks","block LR tests, VIF, proportional-odds check,\nsensitivity runs, multiplicity control","#e6f4ea"),
("7. Interpretation","associations among reported accidents, not causation","#e8f0fa")]
fig,ax=plt.subplots(figsize=(3.45,4.4),dpi=300);ax.set_xlim(0,10);ax.set_ylim(0,len(steps)*2.0)
for i,(t,s,c) in enumerate(steps):
    yy=(len(steps)-1-i)*2.0+.25
    ax.add_patch(FancyBboxPatch((.2,yy),9.6,1.45,boxstyle="round,pad=0.02,rounding_size=0.15",fc=c,ec="#555",lw=.6))
    ax.text(5,yy+1.07,t,ha="center",va="center",fontsize=7.2,fontweight="bold");ax.text(5,yy+.48,s,ha="center",va="center",fontsize=5.8,linespacing=1.25)
    if i<len(steps)-1:ax.annotate("",xy=(5,yy-.02),xytext=(5,yy-.45),arrowprops=dict(arrowstyle="<-",lw=.7,color="#333"))
ax.axis("off");plt.tight_layout(pad=.1);plt.savefig("fig1.png");plt.close();print("figs ok")
