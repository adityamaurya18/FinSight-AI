"""Short-lived parser process. The server never opens untrusted PDFs itself."""
import json
import re
import sys
import pymupdf as pdf


def extract(doc):
    chunks = []
    chars = 0
    for page in doc:
        text = page.get_text("text", sort=True)
        chars += len(text)
        if chars > 2_000_000:
            raise ValueError("Text exceeds the two-million character limit.")
        lines = [" ".join(s.split()) for s in text.splitlines() if s.strip()]
        group = []
        for line in lines:
            for start in range(0, len(line), 680):
                piece = line[start:start+680]
                if group and sum(len(t)+1 for t in group)+len(piece)>850:
                    chunks.append([page.number+1, "\n".join(group)])
                    group = group[-1:] if len(group[-1])<=130 else []
                group.append(piece)
        if group:
            chunks.append([page.number+1, "\n".join(group)])
        if len(chunks)>4000:
            raise ValueError("Too many text sections. Split the PDF into smaller files.")
    if not any(re.search(r"\w{2}", t) for _,t in chunks):
        raise ValueError("No selectable text found. Run OCR before uploading a scan.")
    return {"pages":len(doc),"chunks":chunks}


def main():
    try:
        with pdf.open(stream=sys.stdin.buffer.read(),filetype="pdf") as doc:
            if doc.needs_pass:
                raise ValueError("Upload an unlocked PDF.")
            if not 1 <= len(doc) <= 400:
                raise ValueError("Use a document with 1 to 400 pages.")
            if len(sys.argv)>1:
                page=doc[int(sys.argv[1])-1]
                scale=min(2,1500/max(page.rect.width,page.rect.height))
                sys.stdout.buffer.write(page.get_pixmap(matrix=pdf.Matrix(scale,scale),
                    colorspace=pdf.csRGB,alpha=False,annots=False).tobytes("png"))
            else:
                sys.stdout.buffer.write(json.dumps(extract(doc),ensure_ascii=False).encode())
    except ValueError as exc:
        msg=str(exc)
        if msg.startswith(("Upload an unlocked","Use a document","No selectable","Text exceeds","Too many text")):
            print(msg,file=sys.stderr)
        sys.exit(2)
    except Exception:
        sys.exit(2)


if __name__=="__main__":
    main()
