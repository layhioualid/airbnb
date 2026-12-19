import csv,json,gzip,subprocess,hashlib,io
from pathlib import Path
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
data=json.loads(Path(__file__).with_name("2069616387.json").read_text("utf8"))["data"]["allData"]["datasets"]
def fetch(d):
 city,date=d["link"],d["publishDate"]
 url=quote(d["dataRoot"]+date+"/data/listings.csv.gz",safe=":/%")
 p=Path("Airbnb",city,date,"listings.csv.gz")
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p if p.exists() else p.with_suffix(".gz.part")
 if not p.exists():
  subprocess.run(["curl.exe","-fsSL","--retry","2",url,"-o",str(tmp)],check=True)
 with gzip.open(tmp,"rt",encoding="utf-8-sig",newline="") as f:
  rows=csv.reader(f)
  assert "id" in next(rows)
  n=sum(1 for row in rows)
  assert n
 if tmp!=p: tmp.rename(p)
 print(city,date,n,flush=True)
 return city,date,n,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),url
with ThreadPoolExecutor(4) as pool:
 results=sorted(pool.map(fetch,[d for d in data if d["link"] in ("bordeaux","paris","lyon","pays-basque")]))
with open("Airbnb/inventaire.csv","w",encoding="utf-8-sig",newline="") as f:
 w=csv.writer(f,delimiter=";")
 w.writerow(["territoire","date","annonces","octets","sha256","source"])
 w.writerows(results)
