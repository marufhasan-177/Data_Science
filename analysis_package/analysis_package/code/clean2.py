import pandas as pd, numpy as np, re
d=pd.read_csv("D:\Data_Science\analysis_package\analysis_package\data\final.csv")
L=[("Raw rows in final.csv",len(d))]
d["text"]=(d.title.fillna("")+" | "+d.cause_of_accident.fillna("")+" | "+d.vehicle_type.fillna("")).str.lower()
d["tt"]=(d.title.fillna("")+" | "+d.cause_of_accident.fillna("")).str.lower()
# Step 1 non-road events
excl=r"launch|trawler|\bboat|speedboat|vessel|capsiz|ferry|lighter|fishing|drown|lightning|electrocut|landslide|cylinder|explos|inferno|\bfire\b|burnt|burned|catches fire|\bblaze|sinks|\btrain\b|rail |metro|plane|aircraft|helicopter|surgery|snake|collapse|tailback|traffic jam|torched|protest|strike|block|human chain|banned|remand|arrest|jailed|court|\bprobe|compensat|disinformation|why |how |reasons|suspended|\bheld\b|rumour|rumor|loan|fund|editor|cricket|singer|survives|unhurt|miraculously"
crash=r"crash|collid|collision|run over|ran over|\bhit\b|\bhits\b|hitting|rammed|rams\b|overturn|plunge|knocked|crushed|skid|accident|mowed|struck|trampled|turned turtle|runs over|ploughed|flipped|killed|kills|dies|dead|injur|hurt|loses (arm|leg)"
veh=r"bus|truck|lorry|\bcars?\b|microbus|motorcycle|motorbike|\bbikes?\b|biker|rickshaw|cng|\bvans?\b|pickup|pick-up|tractor|vehicle|cyclist|bicycle|pedestrian|\broad|highway|expressway|human hauler|easy bike|nosimon|leguna|tempo|jeep|scooter|container|tanker|minibus|ambulance"
m=d.tt.str.contains(crash)&d.text.str.contains(veh)&~d.tt.str.contains(excl)
d=d[m].copy();L.append(("Road-crash event filter (keywords; exclusions for non-road, opinion, legal and traffic-jam items)",len(d)))
# Step 1b opinion/policy/legal and multi-event aggregate reports
pol=r"minister|criticis|\bbnp\b|sued|blame|implement|step down|illegal|\bbail|camera|buried|highways\b|on the highways|exhaustion|\bmp\b.*demand|sues|case filed|verdict|workshop|seminar"
agg=r"separate|dists\b|districts|\bcrashes in|\baccidents in|(road|truck|bus) (crashes|accidents)"
ag=d.tt.str.contains(r"road (crashes|accidents)|crashes|accidents")&d.tt.str.contains(r",| and |separate|dists|districts|\d+ (road )?(crashes|accidents)|\b(two|three|four|five) (road )?(crashes|accidents)")
d1=d[~d.tt.str.contains(pol)];L.append(("Removed policy, opinion and legal items (second keyword list)",len(d1)))
d=d1[~ag.reindex(d1.index)];L.append(("Removed multi-event aggregate reports (several crashes in one report)",len(d)))
# Step 2 casualty events only
d=d[(d.number_of_deaths+d.number_of_injured)>=1].copy();L.append(("Kept reports with at least one death or injury",len(d)))
# Step 3 duplicates
d["url_key"]=d.article_url.fillna("NA_"+d.id.astype(str))
d=d.drop_duplicates("url_key");L.append(("Removed repeated article URLs",len(d)))
d=d.drop_duplicates(["accident_date","district","number_of_deaths","number_of_injured","vehicle_type"]);L.append(("Removed same date, district, deaths, injured and vehicle type",len(d)))
d["tnorm"]=d.title.str.lower().str.replace(r"[^a-z0-9 ]","",regex=True).str.strip()
d=d.drop_duplicates(["tnorm","accident_date"]);L.append(("Removed same title on same day",len(d)))
# district / division
div={"Dhaka":"Dhaka Gazipur Narayanganj Munshiganj Manikganj Narsingdi Tangail Kishoreganj Faridpur Gopalganj Madaripur Rajbari Shariatpur",
"Mymensingh":"Mymensingh Jamalpur Netrakona Sherpur","Chattogram":"Chattogram Cumilla Brahmanbaria Chandpur Lakshmipur Noakhali Feni Khagrachhari Rangamati Bandarban Cox's_Bazar",
"Khulna":"Khulna Bagerhat Satkhira Jashore Jhenaidah Magura Narail Kushtia Chuadanga Meherpur","Barishal":"Barishal Barguna Bhola Jhalokati Patuakhali Pirojpur",
"Rajshahi":"Rajshahi Bogra Joypurhat Naogaon Natore Nawabganj Pabna Sirajganj","Rangpur":"Rangpur Dinajpur Gaibandha Kurigram Lalmonirhat Nilphamari Panchagarh Thakurgaon",
"Sylhet":"Sylhet Habiganj Moulvibazar Sunamganj"}
dmap={k.replace("_"," "):v for v,ks in div.items() for k in ks.split()}
assert len(dmap)==64
d["division"]=d.district.map(dmap)
print("unmapped district values:",d[d.district.notna()&d.division.isna()].district.unique())
alias={"ctg":"Chattogram","bogura":"Bogra","jessore":"Jashore","comilla":"Cumilla","barisal":"Barishal","chittagong":"Chattogram","narayanganj":"Narayanganj"}
miss=d.division.isna()
def infer(t):
    t=t.lower()
    for k,v in list(alias.items())+[(x.lower(),x) for x in dmap]:
        if re.search(r"\b"+re.escape(k)+r"\b",t): return v
    return None
inf=d[miss].tt.map(infer);d.loc[miss,"district_inferred"]=inf
d.loc[miss,"division"]=inf.map(dmap)
L.append(("  of which district missing in file",int(miss.sum())));L.append(("  of which district recovered from title/cause text",int(inf.notna().sum())))
# time
d["pub"]=pd.to_datetime(d.accident_date);d["year"]=d.pub.dt.year;d["monthn"]=d.pub.dt.month;d["weekday"]=d.pub.dt.day_name()
d["season"]=np.select([d.monthn.isin([11,12,1,2]),d.monthn.isin([3,4,5])],["Winter (Nov-Feb)","Pre-monsoon (Mar-May)"],"Monsoon (Jun-Oct)")
d["weekend"]=np.where(d.pub.dt.dayofweek.isin([4,5]),"Fri/Sat","Sun-Thu")
# vehicles
t=d.text
d["v_bus"]=t.str.contains(r"\bbus|minibus|coach").astype(int)
d["v_truck"]=t.str.contains(r"truck|lorry|container|tanker|covered van|pick-?up|tractor|dump").astype(int)
d["v_moto"]=t.str.contains(r"motorcycle|motorbike|\bbikes?\b|biker|scooter").astype(int)
d["v_three"]=t.str.contains(r"rickshaw|cng|easy bike|nosimon|leguna|human hauler|tempo|van\b").astype(int)
d["v_car"]=t.str.contains(r"\bcars?\b|microbus|jeep|private car|ambulance").astype(int)
d["veh_known"]=(d[["v_bus","v_truck","v_moto","v_three","v_car"]].sum(axis=1)>0).astype(int)
d["multi_veh"]=d.vehicle_type.fillna("").str.contains(r",| and | & ",case=False).astype(int)
# cause
c=d.tt
d["cause"]=np.select([c.str.contains("head-on|head on"),c.str.contains(r"pedestrian|run over|ran over|knocked|crushed|trampled|mowed|hit by"),
 c.str.contains(r"overturn|plunge|ditch|pond|canal|lost control|turned turtle|roadside tree|skid|flipped|fell|ploughed"),c.str.contains(r"collid|collision|rammed|rams|\bhit|hitting|struck|smash")],
 ["Head-on collision","Struck pedestrian / run over","Loss of control / run-off / overturn","Other collision"],"Other / not stated")
# weather
w=d.condition.fillna("")
d["weather"]=np.select([w==""],["Not recorded"],np.select([w.str.contains(r"rain|shower|drizzle|precip|squall|thunder",case=False),w.str.contains(r"clear|cloud|overcast",case=False)],["Rain / precipitation","Clear / cloudy"],"Fog, dust, other"))
# outcome
dd=d.number_of_deaths
d["fatal"]=(dd>=1).astype(int);d["multi_fatal"]=(dd>=3).astype(int)
d["death_cat"]=pd.cut(dd,[-1,0,1,2,100],labels=["0","1","2","3+"])
d["has_div"]=d.division.notna().astype(int)
d.to_pickle("analysis.pkl");pd.DataFrame(L,columns=["step","n"]).to_csv("flow.csv",index=False)
for a,b in L:print(b,"-",a)
print(d.fatal.value_counts().to_dict(),d.death_cat.value_counts().to_dict())
print(d.division.value_counts(dropna=False).to_dict());print(d.year.value_counts().sort_index().to_dict())
print(d.veh_known.mean(),d.cause.value_counts().to_dict(),d.weather.value_counts().to_dict())
