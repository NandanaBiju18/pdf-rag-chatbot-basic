
from flask import Flask, request, render_template
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import re

app = Flask(__name__)

pages_text = []

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

chunks = []
index = None

@app.route("/")
def home():
    return render_template("index.html")


def chunk_text(text):

    pattern = r'([A-Z][A-Z\s\(\)\-]{5,})'

    matches = list(re.finditer(pattern, text))

    if len(matches) < 2:
        return [text]

    chunks = []

    for i in range(len(matches)):

        start = matches[i].start()

        if i < len(matches) - 1:
            end = matches[i + 1].start()
        else:
            end = len(text)

        chunk = text[start:end].strip()

        if len(chunk) > 100:
            chunks.append(chunk)

    return chunks


@app.route("/upload", methods=["POST"])
def upload():

    global chunks, index, pages_text
    pages_text = []

    chunks = []
    index = None

    if "pdf" not in request.files:
        return "No PDF uploaded", 400

    pdf = request.files["pdf"]

    path = os.path.join(
        UPLOAD_FOLDER,
        pdf.filename
    )

    pdf.save(path)

    reader = PdfReader(path)

    full_text = ""

    for page in reader.pages:

        txt = page.extract_text()

        if txt:
            pages_text.append(txt.strip())
            full_text += "\n" + txt

    if not full_text.strip():
        return "No text extracted"

    full_text = re.sub(
        r"\s+",
        " ",
        full_text
    )

    chunks = chunk_text(full_text)

    embeddings = embed_model.encode(
        chunks,
        normalize_embeddings=True
    )

    embeddings = np.array(
        embeddings,
        dtype="float32"
    )

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    print("\n===================")
    print("TOTAL CHUNKS:", len(chunks))

    for i, c in enumerate(chunks):
        print(f"\nCHUNK {i}")
        print(c[:200])

    print("===================\n")

    return f"PDF uploaded and indexed! Total chunks: {len(chunks)}"


@app.route("/ask", methods=["POST"])
def ask():

    global chunks, index

    if index is None:
        return "Upload PDF first"

    question = request.form.get(
        "question",
        ""
    ).strip()

    if not question:
        return "Question missing"

    if question.lower() in [
        "summary",
        "summarize this document",
        "document summary",
        "what is this document about?"
    ]:

        summary = []

        for chunk in chunks:

            heading = chunk.split("📌")[0].strip()

            if len(heading) > 100:
                heading = heading[:100]

            summary.append(heading)


        return "\n".join(summary)

    query_embedding = embed_model.encode(
        [question],
        normalize_embeddings=True
    )

    query_embedding = np.array(
        query_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        1
    )

    best_idx = indices[0][0]

    if best_idx < 0:
        return "Not found"

    return chunks[best_idx]


if __name__ == "__main__":
    app.run(debug=True)

