from fastapi import FastAPI, UploadFile, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import os

from pdf_loader import load_pdf
from rag import add_document_chunks, search
from openai import OpenAI

client = OpenAI()
templates = Jinja2Templates(directory="templates")
app = FastAPI()

def chunk_text(text: str, size: int = 500):
    return [text[i:i+size] for i in range(0, len(text), size)]

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "answer": ""})

@app.post("/upload", response_class=HTMLResponse)
async def upload(request: Request, pdf: UploadFile):
    file_path = f"temp.pdf"
    with open(file_path, "wb") as f:
        f.write(await pdf.read())

    text = load_pdf(file_path)
    chunks = chunk_text(text)
    add_document_chunks(chunks)

    return templates.TemplateResponse("index.html", {"request": request, "answer": "PDFを取り込みました"})

@app.post("/ask", response_class=HTMLResponse)
async def ask(request: Request, question: str = Form(...)):
    docs = search(question)

    prompt = f"以下の情報を元に質問に答えてください。\n\n参考情報:\n{docs}\n\n質問:\n{question}"

    res = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    answer = res.choices[0].message.content
    return templates.TemplateResponse("index.html", {"request": request, "answer": answer})
