// vectorStore.js
// Simple in-memory vector store for embeddings.
// Each item: { id, text, embedding }

function dot(a, b) {
    return a.reduce((s, v, i) => s + v * b[i], 0);
}
function norm(a) {
    return Math.sqrt(a.reduce((s, v) => s + v * v, 0));
}
function cosineSim(a, b) {
    const n = norm(a) * norm(b);
    if (n === 0) return 0;
    return dot(a, b) / n;
}

class VectorStore {
    constructor() {
        this.items = []; // {id, text, embedding}
    }

    add(id, text, embedding) {
        this.items.push({ id, text, embedding });
    }

    // find top k by cosine similarity
    search(queryEmbedding, k = 3) {
        const scored = this.items.map((it) => ({
            id: it.id,
            text: it.text,
            score: cosineSim(queryEmbedding, it.embedding),
        }));
        scored.sort((a, b) => b.score - a.score);
        return scored.slice(0, k);
    }

    clear() {
        this.items = [];
    }
}

export default new VectorStore();
