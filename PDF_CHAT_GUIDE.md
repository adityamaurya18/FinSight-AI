# FinSight AI • Chat with PDF

Extract the contents next to finsight_app.py and requirements.txt in your existing FinSight-AI folder. Keep document_chat intact. The add-on uses a separate launcher and leaves the existing dashboard source and financial index unchanged. Launching finsight_app directly still runs the original version.

## Run locally on Windows

1. With uv installed, double-click Start-PDF-Chat.cmd. It installs dependencies in %LOCALAPPDATA%\FinSightAI\pdf-venv, runs a test using temporary storage and starts the local server. First installation can take several minutes. Keep the terminal open.
2. Open http://127.0.0.1:8010/pdf-chat and select Example report.pdf. Search for “What was operating income in FY2025?” The first excerpt should show USD 12 million on PDF page 2. Open the page to verify. Try another report, switch between the two and delete the sample.
3. Use Ctrl+C to stop. The overview at / still requires your existing indexed reports. PDF chat works independently of that data.

With an existing Python environment containing the project dependencies, httpx and PyMuPDF, you can also run these from the repository root.

    python test_pdf_chat.py
    python -m uvicorn finsight_pdf:app --host 127.0.0.1 --port 8010

## Answers and evidence

Local search ranks page passages with BM25 and a small English financial synonym list. Hybrid search adds CPU-based MiniLM embeddings, reciprocal rank fusion and cross-encoder reranking. It may download model weights on first use and can be slow on long files. Turn it off if memory is limited.

For generated answers set OPENAI_API_KEY in your private project .env or environment before starting. Never commit the key. OPENAI_MODEL is optional and defaults to gpt-4.1-mini. Enable AI answer to send your question and up to five passages to OpenAI on each request. Usage can incur charges. The app checks citation IDs. Verify figures and claims against the page images, especially units, column alignment and segment totals. Each question stands alone. The original dashboard guardrails and benchmark scores do not apply here.

## Scope and privacy

Use trusted public or synthetic PDFs with selectable text. Run OCR separately on scans. Image-only pages are skipped, and charts are not interpreted. Limits are 20 MiB, 400 pages, two million extracted characters, 4,000 sections and five documents per browser session. Extraction times out after 60 seconds.

The local SQLite file at %USERPROFILE%\.finsight-pdf\documents.sqlite3 contains unencrypted PDF bytes, text and optional embeddings. A browser cookie scopes access. Documents expire 24 hours after upload and cleanup runs on subsequent database access. Delete files before clearing cookies to avoid losing access. Keep the server on loopback. This is a single-user local tool. It does not update Modal, GitHub or your private proxy.

The included test uses synthetic data and simulated AI responses. It makes no paid requests.
