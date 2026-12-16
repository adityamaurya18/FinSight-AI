"""Launch with python -m uvicorn finsight_pdf:app --host 127.0.0.1 --port 8010"""
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).with_name(".env"))
import finsight_app as dashboard
from document_chat.routes import router

app=dashboard.app
if 'href="/pdf-chat"' not in dashboard.HTML:
    dashboard.HTML=dashboard.HTML.replace('</header>','<a href="/pdf-chat">Chat with PDF &#8599;</a></header>',1)
    app.include_router(router)

    @app.middleware("http")
    async def protect_pdf(request,call_next):
        response=await call_next(request)
        if request.url.path.startswith("/pdf-chat"):
            response.headers["Cache-Control"]="private, no-store"
            response.headers["Referrer-Policy"]="no-referrer"
            response.headers["X-Content-Type-Options"]="nosniff"
            response.headers["X-Frame-Options"]="DENY"
        return response
