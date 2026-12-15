"""Run from project root with python -m uvicorn finsight_app:app --host 127.0.0.1"""
import csv
import json
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from threading import Lock
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parent
DB = ROOT / "data/faiss_store/vectors.sqlite3"
PAGES = {"Apple":16, "Microsoft":24, "Tesla":10}
FILES = {f"2024_{c}.pdf": c for c in PAGES}
app = FastAPI(title="FinSight AI")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost","127.0.0.1","testserver"])
lock = Lock()

@lru_cache(maxsize=1)
def chatbot():
    from llm.financial_chatbot import FinancialChatbot
    return FinancialChatbot()

class Question(BaseModel):
    question: str = Field(min_length=1, max_length=800)

@app.post("/api/chat")
def ask(body: Question):
    q = body.question.strip()
    if not q:
        raise HTTPException(422,"Enter a question")
    try:
        with lock:
            result = chatbot().chat(q)
        if result.get("status") == "API_ERROR":
            raise HTTPException(502,"Generation failed. Check your local API configuration.")
        return {k:result.get(k) for k in ("answer","status","sources","input_tokens",
            "output_tokens","retrieval_ms","generation_ms","total_ms","citation_valid")}
    except HTTPException:
        raise
    except Exception as exc:
        print("Chat error:",type(exc).__name__)
        raise HTTPException(500,"Check FinancialChatbot and your local configuration.") from None

@app.get("/reports/{name}")
def report(name:str):
    path = ROOT / "data/raw_pdfs" / name
    if name not in FILES or not path.is_file():
        raise HTTPException(404,"Report unavailable")
    return FileResponse(path,media_type="application/pdf")

@app.get("/api/metrics")
def metrics():
    if not DB.exists():
        raise HTTPException(503,"Run python -m ingestion.local_ingestion first.")
    rows = {c:{"page":p,"values":{}} for c,p in PAGES.items()}
    with closing(sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)) as db:
        for (raw,) in db.execute("SELECT metadata FROM chunks"):
            m = json.loads(raw)
            c = m.get("company")
            if c not in rows or m.get("chunk_type") != "financial_row":
                continue
            if str(m.get("page") or m.get("pdf_page")) != str(PAGES[c]):
                continue
            if Path(m.get("source_file") or "").name != f"2024_{c}.pdf":
                continue
            if str(m.get("page_unit")).lower() != "millions":
                continue
            for year,v in (m.get("financial_values") or {}).items():
                try:
                    value = int(str(v).replace(",",""))
                except ValueError:
                    continue
                data = rows[c]["values"].setdefault(year,{})
                key = m["metric"]
                data[key] = value if data.get(key,value)==value else None
    benchmark = None
    path = ROOT / "evaluation/holdout_results/holdout_results.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig",newline="") as f:
            tests = list(csv.DictReader(f))
        try:
            if tests:
                benchmark = [sum(float(t["hit@1"])==1 for t in tests),len(tests)]
        except (KeyError,TypeError,ValueError):
            pass
    return {"companies":rows,"benchmark":benchmark}

@app.get("/",response_class=HTMLResponse)
def home():
    return HTML

HTML = r"""<!doctype html>
<html lang="en"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FinSight AI | Research desk</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b0f19;color:#f3f4f6;font:16px/1.55 system-ui}
main{max-width:1140px;margin:auto;padding:32px 5%}header,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{border-bottom:1px solid #293648;padding-bottom:20px}strong{font-size:22px}
span,a{color:#5ae1ca}small,p{color:#afbed2}h1{font-size:clamp(26px,4vw,38px);letter-spacing:-1px;margin-bottom:0}
article,section{background:#111a29;border:1px solid #283449;border-radius:16px;padding:22px;min-width:0}
#grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(245px,100%),1fr));gap:14px;margin:18px 0}
b{font-variant-numeric:tabular-nums}article .row{font-size:14px;margin-top:16px}i{display:block;background:#283449;height:5px;margin-top:6px;border-radius:5px}i span{display:block;height:100%;background:#5ae1ca;border-radius:5px}
button,select,input{font:inherit;background:#19283e;color:inherit;border:1px solid #354663;border-radius:9px;padding:10px;max-width:100%}
button,select{cursor:pointer}input{flex:1;min-width:0}form{display:flex;gap:8px;margin:16px 0}form button{background:#5ae1ca;color:#071c21;font-weight:bold;padding-inline:20px}
button:disabled{opacity:.6}#answer{white-space:pre-wrap;overflow-wrap:anywhere}#sources a{display:inline-block;margin:10px 16px 10px 0}
#status{display:block;margin-top:12px;color:#ffca78}.example{font-size:13px;margin:4px 4px 0 0}
</style><main>
<header><strong>FinSight <span>AI</span></strong><small id="bench">Local research desk</small></header>
<div class="row"><h1>Financial overview</h1><select id="year" aria-label="Fiscal year"><option value="2024">FY 2024</option><option value="2023">FY 2023</option><option value="2022">FY 2022</option></select></div>
<p>USD millions · Consolidated income statements from 2024 reports. Bars compare companies within each metric. A dash means missing or conflicting data.</p>
<div id="grid">Loading statements…</div>
<section><strong>Ask FinSight</strong><p>Include company and fiscal year in each question. The year selector applies to the overview only. The first request loads the models.</p>
<button class="example">Compare Apple and Microsoft revenue in 2024.</button>
<button class="example">What was Tesla's gross profit in 2024?</button>
<form><input aria-label="Financial question" required maxlength="800" placeholder="What was Apple's revenue in 2024?"><button>Ask</button></form>
<div aria-live="polite"><b id="status"></b><div id="answer"></div><div id="sources"></div><small id="usage"></small></div></section></main>
<script>
const el=s=>document.querySelector(s), grid=el('#grid'), year=el('#year')
function add(parent,tag,text,cls=''){
 const node=document.createElement(tag)
 node.textContent=text
 node.className=cls
 parent.append(node)
 return node
}
function link(parent,file,page,label){
 if(!file||!Number.isInteger(+page)||+page<1)return
 const a=add(parent,'a',label)
 a.href='/reports/'+encodeURIComponent(file)+'#page='+Number(page)
 a.target='_blank'
 a.rel='noopener'
}
async function request(url,opts){
 const r=await fetch(url,opts), d=await r.json()
 if(!r.ok)throw Error(typeof d.detail==='string'?d.detail:'Request failed. Check PowerShell.')
 return d
}
request('/api/metrics').then(({companies,benchmark})=>{
 if(benchmark)el('#bench').textContent='Saved holdout · retrieval Hit@1  '+benchmark.join(' / ')
 function draw(){
 grid.replaceChildren()
 for(const [name,report] of Object.entries(companies)){
 const card=add(grid,'article','')
 add(card,'strong',name)
 for(const [key,label] of Object.entries({revenue:'Revenue',operating_income:'Operating income',net_income:'Net income'})){
 const get=r=>r.values[year.value]?.[key]
 const v=get(report), max=Math.max(1,...Object.values(companies).map(r=>Math.abs(get(r)||0)))
 const row=add(card,'div','','row')
 add(row,'small',label)
 add(row,'b',v==null?'—':v.toLocaleString('en-US'))
 add(add(card,'i',''),'span','').style.width=(100*Math.abs(v||0)/max)+'%'
 }
 link(add(card,'div','','row'),'2024_'+name+'.pdf',report.page,'View statement · p. '+report.page+' ↗')
 }
 }
 year.onchange=draw
 draw()
}).catch(e=>grid.textContent=e.message)
const input=el('input'), send=el('form button')
document.querySelectorAll('.example').forEach(b=>b.onclick=()=>{input.value=b.textContent;input.focus()})
el('form').onsubmit=async e=>{
 e.preventDefault()
 const question=input.value.trim()
 if(!question||send.disabled)return
 send.disabled=input.disabled=true
 document.querySelectorAll('.example').forEach(b=>b.disabled=true)
 el('#status').textContent='Checking evidence…'
 for(const id of ['#answer','#sources','#usage'])el(id).replaceChildren()
 try{
 const d=await request('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question})})
 el('#status').textContent=d.citation_valid===false?'CITATION REVIEW':d.status
 el('#answer').textContent=d.answer
 for(const s of d.sources||[])link(el('#sources'),s.file,s.page,'['+s.citation+'] '+s.file+' · p. '+s.page)
 el('#usage').textContent='Retrieval '+(d.retrieval_ms??'—')+' ms · Generation '+(d.generation_ms??'—')+' ms · Tokens in / out  '+(d.input_tokens??'—')+' / '+(d.output_tokens??'—')
 }catch(err){el('#status').textContent=err.message}
 finally{send.disabled=input.disabled=false;document.querySelectorAll('.example').forEach(b=>b.disabled=false)}
}
</script></html>"""
