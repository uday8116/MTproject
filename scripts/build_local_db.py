import sqlite3, glob, os, re, json
import pandas as pd
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
con = sqlite3.connect(f"{root}/db/mtproject.sqlite")
# cases: one table, plus long-form case_terms
cases = pd.read_csv(f"{root}/results/cases_clean.csv")
cases.to_sql("cases", con, if_exists="replace", index=False)
rows=[]
for r in cases.itertuples():
    for col,flag in (("observed","observed"),("excluded","excluded")):
        v = getattr(r,col)
        if isinstance(v,str):
            rows += [(r.case_id,t,flag) for t in v.split(";") if t]
pd.DataFrame(rows,columns=["case_id","hpo_id","status"]).to_sql("case_terms",con,if_exists="replace",index=False)
# disease/phenotype annotations
hp = pd.read_csv(f"{root}/data/phenotype.hpoa", sep="\t", comment="#", dtype=str)
hp.to_sql("disease_phenotypes", con, if_exists="replace", index=False)
hp[["database_id","disease_name"]].drop_duplicates().to_sql("diseases",con,if_exists="replace",index=False)
# HPO term names
terms=[];cur={}
for line in open(f"{root}/data/hp.obo"):
    line=line.strip()
    if line=="[Term]": cur={}; terms.append(cur)
    elif line=="[Typedef]": cur={}
    elif ": " in line and cur is not None:
        k,v=line.split(": ",1)
        if k=="id": cur["hpo_id"]=v
        elif k=="name" and "name" not in cur: cur["name"]=v
pd.DataFrame([t for t in terms if "hpo_id" in t and "name" in t]).to_sql("hpo_terms",con,if_exists="replace",index=False)
# every results CSV as results_<name>
for f in sorted(glob.glob(f"{root}/results/*.csv")):
    n=os.path.basename(f)[:-4]
    if n=="cases_clean": continue
    try: pd.read_csv(f).to_sql("results_"+re.sub(r"\W","_",n),con,if_exists="replace",index=False)
    except Exception as e: print("skip",n,e)
# rarebench
for f in glob.glob(f"{root}/data/rarebench/*.jsonl"):
    d=pd.read_json(f,lines=True)
    d=d.map(lambda x: json.dumps(x) if isinstance(x,(list,dict)) else x)
    d.to_sql("rarebench_"+os.path.basename(f)[:-6].lower(),con,if_exists="replace",index=False)
con.execute("create index if not exists i1 on case_terms(case_id)")
con.execute("create index if not exists i2 on disease_phenotypes(database_id)")
con.commit()
for (t,) in con.execute("select name from sqlite_master where type='table' order by 1"):
    print(t, con.execute(f"select count(*) from [{t}]").fetchone()[0])
