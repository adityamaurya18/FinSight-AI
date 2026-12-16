import hashlib
import json
import os
import secrets
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from fastapi import HTTPException

HOME = Path(os.environ.get("FINSIGHT_CHAT_HOME", Path.home()/".finsight-pdf"))
TTL = 86400
MAX_BYTES = 20*1024*1024


def parse(data,page=None):
    args=[sys.executable,str(Path(__file__).with_name("pdf_processor.py"))]
    if page is not None:
        args.append(str(page))
    try:
        result=subprocess.run(args,input=data,capture_output=True,timeout=60)
    except subprocess.TimeoutExpired:
        raise HTTPException(422,"PDF processing timed out. Try a smaller file.")
    if result.returncode:
        msg=result.stderr.decode(errors="replace").strip().splitlines()
        detail="Could not read this PDF."
        if msg and msg[-1].startswith(("Upload an unlocked","Use a document","No selectable","Text exceeds","Too many text")):
            detail=msg[-1][:110]
        raise HTTPException(422,detail)
    return result.stdout if page else json.loads(result.stdout)


@contextmanager
def connection():
    HOME.mkdir(parents=True,exist_ok=True,mode=0o700)
    db=sqlite3.connect(HOME/"documents.sqlite3",timeout=15)
    db.row_factory=sqlite3.Row
    try:
        db.execute("PRAGMA secure_delete=ON")
        db.execute("""CREATE TABLE IF NOT EXISTS docs(
            id TEXT PRIMARY KEY, owner TEXT, name TEXT, created INTEGER,
            pages INTEGER, sections INTEGER, chunks TEXT, pdf BLOB, vectors BLOB)""")
        db.execute("DELETE FROM docs WHERE created<=?",(int(time.time())-TTL,))
        db.commit()
        with db:
            yield db
    finally:
        db.close()


def save(owner,name,data,parsed):
    uid=secrets.token_hex(16)
    with connection() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT count(*) FROM docs WHERE owner=?",(owner,)).fetchone()[0]>=5:
            raise HTTPException(409,"Delete a report first. Each session can hold five PDFs.")
        if db.execute("SELECT count(*) FROM docs").fetchone()[0]>=20:
            raise HTTPException(409,"Local storage limit reached. Delete unused reports.")
        db.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?,NULL)",(uid,owner,name,int(time.time()),
             parsed["pages"],len(parsed["chunks"]),json.dumps(parsed["chunks"],ensure_ascii=False),data))
    return uid


def listing(owner):
    with connection() as db:
        return [dict(r) for r in db.execute(
            "SELECT id,name,pages,sections,created FROM docs WHERE owner=? ORDER BY created DESC,rowid DESC",(owner,))]


def get(owner,uid,preview=False):
    with connection() as db:
        cols="pages,pdf" if preview else "chunks,vectors"
        row=db.execute("SELECT "+cols+" FROM docs WHERE owner=? AND id=?",(owner,uid)).fetchone()
    if row is None:
        raise HTTPException(404,"Document missing or expired. Refresh the list.")
    return row


def vectors(owner,uid,blob):
    with connection() as db:
        db.execute("UPDATE docs SET vectors=? WHERE owner=? AND id=?",(blob,owner,uid))


def remove(owner,uid):
    with connection() as db:
        if not db.execute("DELETE FROM docs WHERE owner=? AND id=?",(owner,uid)).rowcount:
            raise HTTPException(404,"Document missing or expired.")
