// server.js
import express from "express";
import dotenv from "dotenv";
import fetch from "node-fetch"; // or native fetch in Node 18+
import cors from "cors";
// import pkg from "@pinecone-database/pinecone";
// const { PineconeClient } = pkg;
import { Pinecone } from "@pinecone-database/pinecone";
import OpenAI from "openai";


dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

const openai = new OpenAI({
    apiKey: process.env.OPENAI_API_KEY
});

const OPENAI_KEY = process.env.OPENAI_API_KEY;
const PORT = process.env.PORT || 5000;

//create pinecone client
const pinecone = new Pinecone({
    apiKey: process.env.PINECONE_API_KEY,
});

//get pinecone index
const indexName = process.env.PINECONE_INDEX_NAME;
const index = pinecone.index(indexName);
console.log(`Pinecone connected to index: ${indexName}`);

// Helper: get OpenAI embedding for text
async function getEmbedding(text) {
    const resp = await fetch("https://api.openai.com/v1/embeddings", {
        method: "POST",
        headers: {
            "Authorization": `Bearer ${OPENAI_KEY}`,
            "Content-Type": "application/json",
        },
        body: JSON.stringify({
            model: "text-embedding-3-small",
            input: text,
        }),
    });
    const data = await resp.json();
    if (!data || !data.data || !data.data[0]) throw new Error("Invalid embedding response");
    return data.data[0].embedding;
}

// Index documents: split into chunks & upsert into Pinecone
function chunkText(text, maxLength = 1000) {
    const chunks = [];
    let start = 0;

    while (start < text.length) {
        let end = start + maxLength;

        if (end >= text.length) {
            chunks.push(text.slice(start));
            break;
        }

        let lastSpace = text.lastIndexOf(" ", end);
        if (lastSpace <= start) lastSpace = end;
        chunks.push(text.slice(start, lastSpace).trim());
        start = lastSpace;
    }

    return chunks;
}

app.post("/index", async (req, res) => {
    try {
        const { docs } = req.body;
        console.log("Indexing docs:", docs)

        if (!docs || !Array.isArray(docs) || docs.length === 0) {
            return res.status(400).json({ error: "Provide docs: [ 'text1', 'text2', ... ]" });
        }

        const vectors = [];

        for (let i = 0; i < docs.length; i++) {
            const chunks = chunkText(docs[i], 1000);
            for (let j = 0; j < chunks.length; j++) {
                const chunk = chunks[j];
                const id = `doc-${Date.now()}-${i}-${j}`;
                const embedding = await getEmbedding(chunk);
                vectors.push({
                    id,
                    values: embedding,
                    metadata: { text: chunk },
                });
            }
        }

        // Pinecone limits batch upserts to max 100 vectors, so chunk if needed
        const batchSize = 100;
        for (let i = 0; i < vectors.length; i += batchSize) {
            const batch = vectors.slice(i, i + batchSize);

            console.log("Batch to upsert:", batch);
            // Validation check:
            if (!Array.isArray(batch)) {
                throw new Error("Batch is not an array");
            }

            for (const vec of batch) {
                if (typeof vec.id !== "string") {
                    throw new Error("Vector id must be a string");
                }
                if (!Array.isArray(vec.values) || !vec.values.every(n => typeof n === "number")) {
                    throw new Error("Vector values must be an array of numbers");
                }
                if (typeof vec.metadata !== "object") {
                    throw new Error("Vector metadata must be an object");
                }
            }
            await index.upsert({
                vectors: batch
            });
        }

        res.json({ status: "ok", indexed: vectors.length });
    } catch (error) {
        console.error(error);
        res.status(500).json({ error: error.message });
    }
});

// Query Pinecone with question embedding + get top-k context chunks
app.post("/rag", async (req, res) => {
    try {
        const { question } = req.body;
        if (!question) return res.status(400).json({ error: "Provide question" });

        const qEmbedding = await getEmbedding(question);

        const queryResponse = await index.query({
            queryRequest: {
                topK: 3,
                vector: qEmbedding,
                includeMetadata: true,
            },
        });

        const retrieved = queryResponse.matches.map((m) => ({
            id: m.id,
            score: m.score,
            text: m.metadata.text,
        }));

        const context = retrieved
            .map(
                (t, i) => `Source ${i + 1} (score: ${t.score.toFixed(3)}):\n${t.text}`
            )
            .join("\n\n---\n\n");

        const systemPrompt = `You are a helpful assistant answering questions using the provided context. Only answer based on the context; otherwise say "I don't know."`;
        const userPrompt = `Context:\n${context}\n\nQuestion: ${question}\n\nAnswer based only on the context above.`;

        const chatResp = await fetch("https://api.openai.com/v1/chat/completions", {
            method: "POST",
            headers: {
                "Authorization": `Bearer ${OPENAI_KEY}`,
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                model: "gpt-4o-mini",
                messages: [
                    { role: "system", content: systemPrompt },
                    { role: "user", content: userPrompt },
                ],
                max_tokens: 600,
            }),
        });

        const chatData = await chatResp.json();
        const answer =
            chatData.choices && chatData.choices[0] && chatData.choices[0].message
                ? chatData.choices[0].message.content
                : "No answer returned";

        res.json({ answer, retrieved });
    } catch (error) {
        console.error(error);
        res.status(500).json({ error: error.message });
    }
});

// Optional: Clear Pinecone index (careful!)
app.post("/clear-store", async (req, res) => {
    try {
        await index.delete({ deleteAll: true });
        res.json({ status: "cleared" });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

app.listen(PORT, () => {
    console.log(`Pinecone RAG backend listening on http://localhost:${PORT}`);
});
