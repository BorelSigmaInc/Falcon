"use client";

import { useEffect, useState } from "react";

type Lane = {
  device: string;
  backend?: string;
  cut_value?: number | null;
  bitstring?: number[];
  partition?: { S: number[]; V_minus_S: number[] };
  elapsed_ms?: number | null;
  optimal?: boolean;
  notes?: string;
  error?: string;
  used_physical_gpu?: boolean;
  samples?: number;
};

type Problem = {
  id: string;
  name: string;
  n: number;
  edge_count: number;
  objective: string;
  ideal_solution: Record<string, string>;
  falcon_approach: Record<string, string>;
};

type SolveResponse = {
  instance: string;
  n: number;
  results: Lane[];
  winner: {
    device: string;
    cut_value: number;
    bitstring?: number[];
    partition?: { S: number[]; V_minus_S: number[] };
    backend?: string;
  } | null;
};

export function SolveStudio() {
  const [problem, setProblem] = useState<Problem | null>(null);
  const [result, setResult] = useState<SolveResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/problem")
      .then(async (r) => {
        if (!r.ok) throw new Error(await r.text());
        return r.json();
      })
      .then(setProblem)
      .catch((e) => setError(String(e)));
  }, []);

  async function runSolve() {
    setBusy(true);
    setError(null);
    try {
      const r = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ devices: ["cpu", "gpu", "qpu"] }),
      });
      if (!r.ok) throw new Error(await r.text());
      setResult(await r.json());
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="grid" style={{ gap: "1.25rem" }}>
      <div className="grid two">
        <section className="panel">
          <h2>Problem</h2>
          {problem ? (
            <>
              <p className="meta">
                <span className="mono">{problem.id}</span> — {problem.name} · n=
                {problem.n} · edges={problem.edge_count}
              </p>
              <p className="meta">{problem.objective}</p>
              <h3>Ideal solution</h3>
              <ul className="tight">
                {Object.entries(problem.ideal_solution).map(([k, v]) => (
                  <li key={k}>
                    <strong>{k}</strong>: {v}
                  </li>
                ))}
              </ul>
              <h3>Falcon approach</h3>
              <ul className="tight">
                {Object.entries(problem.falcon_approach).map(([k, v]) => (
                  <li key={k}>
                    <strong>{k.toUpperCase()}</strong>: {v}
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <p className="meta">Loading problem definition…</p>
          )}
          <div style={{ marginTop: "1rem" }}>
            <button type="button" onClick={runSolve} disabled={busy}>
              {busy ? "Solving on CPU + GPU + QPU…" : "Solve with CPU + GPU + QPU"}
            </button>
          </div>
          {error ? <p className="error meta">{error}</p> : null}
        </section>

        <section className={`panel ${result?.winner ? "winner" : ""}`}>
          <h2>Winner</h2>
          {result?.winner ? (
            <>
              <p className="score">{result.winner.cut_value.toFixed(3)}</p>
              <p className="meta mono">
                device={result.winner.device} · {result.winner.backend}
              </p>
              <p className="meta mono">
                bits=[{result.winner.bitstring?.join("")}]
              </p>
              <p className="meta mono">
                S=[{result.winner.partition?.S.join(",")}] · V\\S=[
                {result.winner.partition?.V_minus_S.join(",")}]
              </p>
            </>
          ) : (
            <p className="meta">Run a solve to compare lanes.</p>
          )}
        </section>
      </div>

      <div className="grid three">
        {(["cpu", "gpu", "qpu"] as const).map((device) => {
          const lane = result?.results.find((r) => r.device === device);
          return (
            <section key={device} className={`panel lane-${device}`}>
              <h3>{device.toUpperCase()}</h3>
              {lane ? (
                lane.error ? (
                  <p className="error meta">{lane.error}</p>
                ) : (
                  <>
                    <p className="score">{Number(lane.cut_value).toFixed(3)}</p>
                    <p className="meta mono">{lane.backend}</p>
                    <p className="meta mono">{lane.elapsed_ms} ms</p>
                    {lane.optimal ? <p className="meta">exact optimum</p> : null}
                    {lane.used_physical_gpu === false ? (
                      <p className="meta">GPU path fell back</p>
                    ) : null}
                    {typeof lane.samples === "number" ? (
                      <p className="meta">{lane.samples} samples</p>
                    ) : null}
                    <p className="meta">{lane.notes}</p>
                  </>
                )
              ) : (
                <p className="meta">—</p>
              )}
            </section>
          );
        })}
      </div>
    </div>
  );
}
