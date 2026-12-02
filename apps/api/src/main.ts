import cors from "cors";
import express from "express";

const PORT = Number(process.env.PORT ?? 4000);
const SOLVER_URL = process.env.SOLVER_URL ?? "http://127.0.0.1:4500";

const app = express();
app.use(cors());
app.use(express.json());

app.get("/health", (_req, res) => {
  res.json({ service: "falcon-api", status: "ok", solver: SOLVER_URL });
});

app.get("/api/v1/problems", async (_req, res) => {
  try {
    const r = await fetch(`${SOLVER_URL}/v1/problems`);
    const body = await r.json();
    res.status(r.status).json(body);
  } catch (err) {
    res.status(502).json({ error: "solver_unreachable", detail: String(err) });
  }
});

app.get("/api/v1/problem", async (req, res) => {
  try {
    const id = encodeURIComponent(String(req.query.id ?? "falcon-demo-v1"));
    const prompt = req.query.prompt ? `&prompt=${encodeURIComponent(String(req.query.prompt))}` : "";
    const r = await fetch(`${SOLVER_URL}/v1/problem?id=${id}${prompt}`);
    const body = await r.json();
    res.status(r.status).json(body);
  } catch (err) {
    res.status(502).json({ error: "solver_unreachable", detail: String(err) });
  }
});

app.post("/api/v1/analyze", async (req, res) => {
  try {
    const r = await fetch(`${SOLVER_URL}/v1/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req.body ?? {}),
    });
    const body = await r.json();
    res.status(r.status).json(body);
  } catch (err) {
    res.status(502).json({ error: "solver_unreachable", detail: String(err) });
  }
});

app.post("/api/v1/solve", async (req, res) => {
  try {
    const r = await fetch(`${SOLVER_URL}/v1/solve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req.body ?? {}),
    });
    const body = await r.json();
    res.status(r.status).json(body);
  } catch (err) {
    res.status(502).json({ error: "solver_unreachable", detail: String(err) });
  }
});

app.listen(PORT, "0.0.0.0", () => {
  // eslint-disable-next-line no-console
  console.log(`falcon-api listening on :${PORT} → solver ${SOLVER_URL}`);
});
