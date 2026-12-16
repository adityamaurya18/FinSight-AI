import hashlib
import os
import re
import secrets
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import unquote
from fastapi import APIRouter,Depends,HTTPException,Request
from fastapi.responses import HTMLResponse,Response
from pydantic import BaseModel,Field
from starlette.concurrency import run_in_threadpool
from . import store,retrieval

router=APIRouter(prefix="/pdf-chat")
COOKIE="fs_pdf_session"
slots=BoundedSemaphore(1)


def owner(request:Request):
    token=request.cookies.get(COOKIE,"")
    if not re.fullmatch("[a-f0-9]{64}",token):
        raise HTTPException(401,"Reload PDF chat to start a session.")
    if request.method!="GET" and request.headers.get("x-finsight")!="pdf":
        raise HTTPException(403,"Use the PDF chat page.")
    return hashlib.sha256(token.encode()).hexdigest()


@router.get("",response_class=HTMLResponse)
def home(request:Request):
    response=HTMLResponse(Path(__file__).with_name("index.html").read_text(encoding="utf-8"))
    token=request.cookies.get(COOKIE,"")
    if not re.fullmatch("[a-f0-9]{64}",token):
        token=secrets.token_hex(32)
    response.set_cookie(COOKIE,token,max_age=86400,httponly=True,samesite="strict",
        path="/pdf-chat",secure=request.url.scheme=="https")
    return response


@router.get("/docs")
def documents(user:str=Depends(owner)):
    return {"documents":store.listing(user),"ai":bool(os.getenv("OPENAI_API_KEY","").strip())}


@router.post("/docs",status_code=201)
async def upload(request:Request,user:str=Depends(owner)):
    if request.headers.get("content-type")!="application/pdf":
        raise HTTPException(415,"Choose a PDF.")
    name=re.split(r"[\\/]",unquote(request.headers.get("x-filename","report.pdf")))[-1]
    name="".join(c for c in name if c.isprintable()).strip()
    if not name.lower().endswith(".pdf") or len(name)>200:
        raise HTTPException(422,"Choose a .pdf file with a name up to 200 characters.")
    if not slots.acquire(False):
        raise HTTPException(429,"Another operation is running. Try again shortly.")
    try:
        data=bytearray()
        async for block in request.stream():
            if len(data)+len(block)>store.MAX_BYTES:
                raise HTTPException(413,"Maximum upload size is 20 MiB.")
            data.extend(block)
        if not data.startswith(b"%PDF-"):
            raise HTTPException(422,"Invalid PDF header.")
        raw=bytes(data)
        parsed=await run_in_threadpool(store.parse,raw)
        uid=await run_in_threadpool(store.save,user,name,raw,parsed)
        return {"id":uid}
    finally:
        slots.release()


@router.delete("/docs/{uid}")
def delete(uid:str,user:str=Depends(owner)):
    store.remove(user,uid)
    return {"deleted":True}


@router.get("/docs/{uid}/pages/{page}")
def preview(uid:str,page:int,user:str=Depends(owner)):
    row=store.get(user,uid,True)
    if not 1<=page<=row["pages"]:
        raise HTTPException(404,"Page missing.")
    return Response(store.parse(row["pdf"],page),media_type="image/png")


class Question(BaseModel):
    question:str=Field(min_length=1,max_length=800)
    hybrid:bool=False
    ai:bool=False


@router.post("/docs/{uid}/ask")
def ask(uid:str,body:Question,user:str=Depends(owner)):
    if not body.question.strip():
        raise HTTPException(422,"Enter a question.")
    if not slots.acquire(False):
        raise HTTPException(429,"Another operation is running. Try again shortly.")
    try:
        return retrieval.ask(user,uid,body.question.strip(),body.hybrid,body.ai)
    finally:
        slots.release()
