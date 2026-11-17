"""
PHASE 3: Chat with your PDFs (answers + page citations)
Goal: retrieve chunks from ChromaDB, send them to the LLM, and show
which file and page the answer came from.
Needs Ollama running with:  ollama pull llama3.2
Run:  python phase3_chat.py
"""

import ollama
from phase2_index import build_index, search

LLM_MODEL = "llama3.2"
MIN_SCORE = 0.25   # ignore chunks that are clearly unrelated


def generate(question, results):
    # Label every chunk so the LLM can cite it, e.g. [novabike_manual.pdf p.2]
    context = "\n\n".join(
        f'[{meta["source"]} p.{meta["page"]}]\n{doc}' for doc, meta, _ in results
    )
    prompt = f"""Answer the question using ONLY the context below.
After each fact, cite its source in square brackets, like [file.pdf p.3].
If the answer is not in the context, say "I don't know based on the documents."

Context:
{context}

Question: {question}
Answer:"""
    response = ollama.chat(model=LLM_MODEL, messages=[{"role": "user", "content": prompt}])
    return response["message"]["content"]


if __name__ == "__main__":
    collection = build_index()
    print("Ready! Ask about your PDFs. Type 'exit' to quit.\n")

    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue

        results = [r for r in search(collection, q) if r[2] >= MIN_SCORE]
        if not results:
            print("\nAssistant: I don't know based on the documents. (no relevant chunks found)\n")
            continue

        try:
            answer = generate(q, results)
        except Exception as e:
            print(f"\n[LLM error] {e}\nIs Ollama running? Did you run: ollama pull llama3.2 ?\n")
            continue

        print(f"\nAssistant: {answer}")
        sources = sorted({f'{m["source"]} p.{m["page"]}' for _, m, _ in results})
        print("Sources: " + ", ".join(sources) + "\n")
