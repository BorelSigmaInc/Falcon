"use client";

import { useEffect, useState } from "react";
import { DecisionTree } from "@/components/DecisionTree";
import { ActionButton } from "@/components/ui";
import {
  METHOD_LABELS,
  approachLabel,
  displayBackend,
  displayCompiler,
  methodLabel,
} from "@/lib/labels";

type Solution = Record<string, unknown> & {
  type?: string;
  status?: string;
};

type Lane = {
  device: string;
  backend?: string;
  score?: number | null;
  cut_value?: number | null;
  bitstring?: number[];
  partition?: { S: number[]; V_minus_S: number[] };
  elapsed_ms?: number | null;
  optimal?: boolean;
  notes?: string;
  error?: string;
  used_physical_gpu?: boolean;
  samples?: number;
  queries?: number;
  secret_found?: boolean;
  true_secret?: number[];
  fit?: number;
  quality?: number;
  solved?: boolean;
  solution?: Solution;
};

type Requirements = {
  size_n: number;
  problem_class: string;
  formulation: string;
  parallel_degree: number;
  quantum_structure: number;
  exactness_need: number;
  cpu_fit: number;
  gpu_fit: number;
  qpu_fit: number;
  summary: string;
  objective: string;
  compiler?: string;
  llm_provider?: string | null;
  llm_rationale?: string | null;
  assistant_reply?: string | null;
};

type ProblemSummary = {
  id: string;
  name: string;
  layman?: string;
  score_metric?: string;
  n?: number | null;
};

type Problem = ProblemSummary & {
  edge_count?: number;
  objective: string;
  ideal_solution: Record<string, string>;
  falcon_approach: Record<string, string>;
  secret_length?: number;
  prompt?: string;
  requirements?: Requirements | null;
  compiler?: string;
  llm_provider?: string | null;
  llm_rationale?: string | null;
  assistant_reply?: string | null;
};

type SolveResponse = {
  instance: string;
  name?: string;
  score_metric?: string;
  n: number;
  prompt?: string;
  requirements?: Requirements;
  results: Lane[];
  solution?: Solution | null;
  solved?: boolean;
  winner: {
    device: string;
    score?: number;
    cut_value?: number;
    bitstring?: number[];
    partition?: { S: number[]; V_minus_S: number[] };
    backend?: string;
    queries?: number;
    secret_found?: boolean;
    fit?: number;
    quality?: number;
    solution?: Solution;
    solved?: boolean;
  } | null;
};

function laneScore(lane: Lane | undefined): number | null {
  if (!lane) return null;
  if (typeof lane.score === "number") return lane.score;
  if (typeof lane.cut_value === "number") return lane.cut_value;
  return null;
}

function formatSolution(solution: Solution | null | undefined): string {
  if (!solution) return "";
  const type = String(solution.type ?? "solution");
  if (type === "bernstein_vazirani") {
    const bits = Array.isArray(solution.hidden_string)
      ? (solution.hidden_string as number[]).join("")
      : "";
    return `${type} · hidden_string=[${bits}] · queries=${solution.oracle_queries} · ${solution.status}`;
  }
  if (type === "maxcut") {
    return `${type} · cut_value=${solution.cut_value} · ${solution.status}`;
  }
  if (type === "schedule") {
    return `${type} · makespan=${solution.makespan} · machines=${solution.machines} · ${solution.status}`;
  }
  if (type === "knapsack") {
    const items = Array.isArray(solution.selected_items)
      ? (solution.selected_items as number[]).join(",")
      : "";
    return `${type} · value=${solution.total_value} · weight=${solution.total_weight}/${solution.capacity} · items=[${items}] · ${solution.status}`;
  }
  if (type === "linear_system") {
    return `${type} · residual=${solution.residual_norm} · ${solution.status}`;
  }
  if (type === "search") {
    return `${type} · found=${solution.found_index} · marked=${solution.marked_index} · queries=${solution.oracle_queries} · ${solution.status}`;
  }
  if (type === "route") {
    const tour = Array.isArray(solution.tour)
      ? (solution.tour as number[]).join("→")
      : "";
    return `${type} · distance=${solution.distance} · tour=${tour} · ${solution.status}`;
  }
  return `${type} · ${solution.status ?? "solved"}`;
}

const CUSTOM_ID = "custom";

const ROUTE_SAMPLE =
  "Optimise a delivery route for 8 stops in London. Start and end at the depot, visit every stop once, and minimise total distance.";

const CHAT_SAMPLES = [
  ROUTE_SAMPLE,
  "Plan a courier tour across 6 neighbourhood stops and return to base.",
  "Recover an 8-bit hidden string from a parity oracle with minimal queries.",
];

const CUSTOM_PLACEHOLDER =
  "Chat a problem — e.g. optimise a delivery route for 8 stops starting and ending at the depot.";

export function SolveStudio() {
  const [catalog, setCatalog] = useState<ProblemSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>(CUSTOM_ID);
  const [prompt, setPrompt] = useState<string>("");
  const [problem, setProblem] = useState<Problem | null>(null);
  const [result, setResult] = useState<SolveResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const isCustom = selectedId === CUSTOM_ID;
  const requirements = problem?.requirements ?? result?.requirements ?? null;

  useEffect(() => {
    fetch("/api/problems")
      .then(async (r) => {
        if (!r.ok) throw new Error(await r.text());
        return r.json();
      })
      .then((data) => {
        const list = (data.problems ?? []) as ProblemSummary[];
        setCatalog(list);
        if (list.length && !list.some((p) => p.id === selectedId)) {
          setSelectedId(list[0].id);
        }
      })
      .catch((e) => setError(String(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    setResult(null);
    setError(null);
    if (isCustom) {
      if (!prompt.trim()) {
        fetch(`/api/problem?id=${CUSTOM_ID}`)
          .then(async (r) => {
            if (!r.ok) throw new Error(await r.text());
            return r.json();
          })
          .then(setProblem)
          .catch((e) => setError(String(e)));
        return;
      }
      return;
    }
    fetch(`/api/problem?id=${encodeURIComponent(selectedId)}`)
      .then(async (r) => {
        if (!r.ok) throw new Error(await r.text());
        return r.json();
      })
      .then(setProblem)
      .catch((e) => setError(String(e)));
  }, [selectedId, isCustom]); // eslint-disable-line react-hooks/exhaustive-deps

  async function analyzePrompt() {
    if (!prompt.trim()) {
      setError("Enter a problem brief before analysing requirements.");
      return;
    }
    setAnalyzing(true);
    setError(null);
    try {
      const r = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
      });
      if (!r.ok) throw new Error(await r.text());
      setProblem(await r.json());
    } catch (e) {
      setError(String(e));
    } finally {
      setAnalyzing(false);
    }
  }

  async function runSolve() {
    if (isCustom && !prompt.trim()) {
      setError("Enter a problem brief before executing lanes.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const payload = isCustom
        ? { instance: CUSTOM_ID, prompt, devices: ["cpu", "gpu", "qpu"] }
        : { instance: selectedId, devices: ["cpu", "gpu", "qpu"] };
      const r = await fetch("/api/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!r.ok) throw new Error(await r.text());
      const body = (await r.json()) as SolveResponse;
      setResult(body);
      const solvedRequirements = body.requirements;
      if (solvedRequirements) {
        setProblem((prev) =>
          prev
            ? {
                ...prev,
                n: body.n,
                requirements: solvedRequirements,
                layman: solvedRequirements.summary,
                objective: solvedRequirements.objective,
              }
            : prev,
        );
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  }

  const winnerScore =
    result?.winner?.score ?? result?.winner?.cut_value ?? null;
  const canSolve = isCustom ? Boolean(prompt.trim()) : Boolean(problem);

  return (
    <div className="studio">
      <section>
        <div className="section-kicker">
          <span className="label label-12 c-40">01</span>
          <span className="line" />
          <span className="label label-12 c-black">Choose a problem</span>
        </div>
        <p className="p-18 c-60" style={{ maxWidth: "58rem", marginBottom: "2.4rem" }}>
          Use a catalogue instance, or write any brief. Falcon extracts system requirements,
          compiles a solvable formulation, and scores classical, parallel, and quantum methods.
        </p>
        <div className="problem-scroll" role="listbox" aria-label="Problems">
          {catalog.map((p, index) => {
            const active = p.id === selectedId;
            return (
              <button
                key={p.id}
                type="button"
                role="option"
                aria-selected={active}
                className={`problem-option ${active ? "active" : ""}`}
                onClick={() => setSelectedId(p.id)}
              >
                <span className="label label-12 c-40">
                  {String(index + 1).padStart(2, "0")} · {p.id}
                </span>
                <strong className="c-black">{p.name}</strong>
                <span className="meta" style={{ margin: 0 }}>
                  {p.layman}
                </span>
              </button>
            );
          })}
        </div>
      </section>

      {isCustom ? (
        <section className="panel chat-panel">
          <div className="section-kicker" style={{ marginBottom: "1.6rem" }}>
            <span className="label label-12 c-40">01b</span>
            <span className="line" />
            <span className="label label-12 c-black">Chat brief</span>
          </div>
          <p className="meta" style={{ marginBottom: "1.6rem" }}>
            Sample: route optimisation. A language-model compiler turns your brief into a concrete
            instance, then Falcon compares classical, parallel, and quantum methods.
          </p>
          <div className="chat-samples">
            {CHAT_SAMPLES.map((sample) => (
              <button
                key={sample}
                type="button"
                className="chat-sample"
                onClick={() => {
                  setPrompt(sample);
                  setResult(null);
                }}
              >
                {sample}
              </button>
            ))}
          </div>
          <div className="chat-log">
            <div className="chat-bubble user">
              <span className="label label-12 c-40">You</span>
              <p>{prompt.trim() || "Type a route or other computational brief below."}</p>
            </div>
            <div className="chat-bubble assistant">
              <span className="label label-12 c-40">Falcon</span>
              <p>
                {problem?.assistant_reply ||
                  requirements?.assistant_reply ||
                  "Send a brief to compile requirements, then compare solution methods."}
              </p>
              {problem?.compiler || requirements?.compiler ? (
                <p className="meta mono" style={{ marginTop: "0.8rem", marginBottom: 0 }}>
                  {displayCompiler(problem?.compiler ?? requirements?.compiler)}
                  {(problem?.llm_rationale || requirements?.llm_rationale) &&
                  !/bedrock|anthropic|llm_fallback/i.test(
                    problem?.llm_rationale ?? requirements?.llm_rationale ?? "",
                  )
                    ? ` · ${problem?.llm_rationale ?? requirements?.llm_rationale}`
                    : ""}
                </p>
              ) : null}
            </div>
          </div>
          <textarea
            className="brief-input"
            value={prompt}
            onChange={(e) => {
              setPrompt(e.target.value);
              setResult(null);
            }}
            placeholder={CUSTOM_PLACEHOLDER}
            rows={5}
          />
          <div className="panel-actions">
            <ActionButton onClick={analyzePrompt} disabled={analyzing || !prompt.trim()}>
              {analyzing ? "Compiling…" : "Send & compile"}
            </ActionButton>
            <ActionButton onClick={runSolve} disabled={busy || !prompt.trim()}>
              {busy ? "Solving…" : "Solve with methods"}
            </ActionButton>
          </div>
        </section>
      ) : null}

      <div className="studio-grid two">
        <section className="panel">
          <div className="section-kicker" style={{ marginBottom: "1.6rem" }}>
            <span className="label label-12 c-40">02</span>
            <span className="line" />
            <span className="label label-12 c-black">Problem</span>
          </div>
          {problem ? (
            <>
              <p className="meta mono">
                {problem.id} — {problem.name}
                {typeof problem.n === "number" ? ` · n=${problem.n}` : ""}
                {typeof problem.edge_count === "number" && problem.edge_count > 0
                  ? ` · edges=${problem.edge_count}`
                  : ""}
              </p>
              <p className="p-18 c-60" style={{ marginBottom: "1.6rem" }}>
                {problem.layman ?? problem.objective}
              </p>
              <p className="meta mono">score: {problem.score_metric}</p>
              {requirements ? (
                <>
                  <h3 className="p-28 c-black" style={{ margin: "2.4rem 0 1.2rem" }}>
                    System requirements
                  </h3>
                  <ul className="tight">
                    <li>
                      <strong>class</strong>: {requirements.problem_class} ·{" "}
                      <strong>formulation</strong>: {requirements.formulation}
                    </li>
                    <li>
                      <strong>exactness</strong>: {requirements.exactness_need.toFixed(3)} ·{" "}
                      <strong>parallel</strong>: {requirements.parallel_degree.toFixed(3)} ·{" "}
                      <strong>quantum</strong>: {requirements.quantum_structure.toFixed(3)}
                    </li>
                    <li>
                      <strong>method fit</strong>: classical {requirements.cpu_fit.toFixed(3)} ·
                      parallel {requirements.gpu_fit.toFixed(3)} · quantum{" "}
                      {requirements.qpu_fit.toFixed(3)}
                    </li>
                  </ul>
                </>
              ) : null}
              <h3 className="p-28 c-black" style={{ margin: "2.4rem 0 1.2rem" }}>
                Ideal solution
              </h3>
              <ul className="tight">
                {Object.entries(problem.ideal_solution ?? {}).map(([k, v]) => (
                  <li key={k}>
                    <strong>{approachLabel(k)}</strong>: {v}
                  </li>
                ))}
              </ul>
              <h3 className="p-28 c-black" style={{ margin: "2.4rem 0 1.2rem" }}>
                Method outline
              </h3>
              <ul className="tight">
                {Object.entries(problem.falcon_approach ?? {}).map(([k, v]) => (
                  <li key={k}>
                    <strong>{approachLabel(k)}</strong>: {v}
                  </li>
                ))}
              </ul>
            </>
          ) : (
            <p className="meta">Loading problem definition…</p>
          )}
          <div className="panel-actions">
            <ActionButton onClick={runSolve} disabled={busy || !canSolve}>
              {busy ? "Executing…" : "Execute hybrid solve"}
            </ActionButton>
          </div>
          {error ? <p className="error meta">{error}</p> : null}
        </section>

        <section className={`panel ${result?.winner ? "winner" : ""}`}>
          <div className="section-kicker" style={{ marginBottom: "1.6rem" }}>
            <span className="label label-12 c-40">03</span>
            <span className="line" />
            <span className="label label-12 c-black">Leading result</span>
          </div>
          {result?.winner && winnerScore != null ? (
            <>
              <p className="label label-12 c-blue" style={{ marginBottom: "0.8rem" }}>
                {result.solved || result.winner.solved ? "Solved" : "Incomplete"}
              </p>
              <p className="score c-blue">{Number(winnerScore).toFixed(3)}</p>
              <p className="meta mono">
                method={methodLabel(result.winner.device)} ·{" "}
                {displayBackend(result.winner.device, result.winner.backend)}
              </p>
              {(result.solution || result.winner.solution) && (
                <p className="meta mono">
                  solution: {formatSolution(result.solution ?? result.winner.solution)}
                </p>
              )}
              {typeof result.winner.fit === "number" ? (
                <p className="meta mono">
                  fit={result.winner.fit.toFixed(3)}
                  {typeof result.winner.quality === "number"
                    ? ` · quality=${result.winner.quality.toFixed(3)}`
                    : ""}
                </p>
              ) : null}
              {typeof result.winner.queries === "number" ? (
                <p className="meta mono">oracle_queries={result.winner.queries}</p>
              ) : null}
              {result.winner.bitstring ? (
                <p className="meta mono">
                  assignment=[{result.winner.bitstring.join("")}]
                </p>
              ) : null}
              {result.winner.partition ? (
                <p className="meta mono">
                  S=[{result.winner.partition.S.join(",")}] · {"V\\S=["}
                  {result.winner.partition.V_minus_S.join(",")}]
                </p>
              ) : null}
              {result.score_metric ? <p className="meta">{result.score_metric}</p> : null}
            </>
          ) : (
            <p className="p-18 c-60">Execute a solve to compare method scores.</p>
          )}
        </section>
      </div>

      <section>
        <div className="section-kicker">
          <span className="label label-12 c-40">04</span>
          <span className="line" />
          <span className="label label-12 c-black">Solution methods</span>
        </div>
        <div className="lanes">
          {(["cpu", "gpu", "qpu"] as const).map((device) => {
            const lane = result?.results.find((r) => r.device === device);
            const score = laneScore(lane);
            const copy = METHOD_LABELS[device];
            const fit =
              lane?.fit ??
              (device === "cpu"
                ? requirements?.cpu_fit
                : device === "gpu"
                  ? requirements?.gpu_fit
                  : requirements?.qpu_fit);
            return (
              <article key={device} className={`lane lane-${device}`}>
                <span className="label label-12 c-40">{copy.title}</span>
                <p className="meta" style={{ marginTop: "0.6rem" }}>
                  {copy.subtitle}
                </p>
                {typeof fit === "number" ? (
                  <p className="meta mono">requirement_fit={fit.toFixed(3)}</p>
                ) : null}
                {lane ? (
                  lane.error ? (
                    <p className="error meta">{lane.error}</p>
                  ) : (
                    <>
                      <p className="score">
                        {score == null ? "—" : Number(score).toFixed(3)}
                      </p>
                      <p className="meta mono">
                        {displayBackend(device, lane.backend)}
                      </p>
                      <p className="meta mono">{lane.elapsed_ms} ms</p>
                      {typeof lane.quality === "number" ? (
                        <p className="meta mono">quality={lane.quality.toFixed(3)}</p>
                      ) : null}
                      {typeof lane.queries === "number" ? (
                        <p className="meta mono">oracle_queries={lane.queries}</p>
                      ) : null}
                      {lane.secret_found != null ? (
                        <p className="meta">
                          hidden string {lane.secret_found ? "recovered" : "not recovered"}
                          {lane.true_secret
                            ? ` · target=[${lane.true_secret.join("")}]`
                            : ""}
                        </p>
                      ) : null}
                      {lane.bitstring ? (
                        <p className="meta mono">
                          assignment=[{lane.bitstring.join("")}]
                        </p>
                      ) : null}
                      {lane.optimal ? (
                        <p className="meta">Certified / query-optimal for this instance</p>
                      ) : null}
                      {lane.used_physical_gpu === true ? (
                        <p className="meta">Parallel device available</p>
                      ) : null}
                      {lane.used_physical_gpu === false ? (
                        <p className="meta">Parallel device unavailable — classical fallback</p>
                      ) : null}
                      {typeof lane.samples === "number" ? (
                        <p className="meta">{lane.samples.toLocaleString()} samples / masks</p>
                      ) : null}
                      {lane.solution ? (
                        <p className="meta mono">{formatSolution(lane.solution)}</p>
                      ) : null}
                      <p className="meta">{lane.notes}</p>
                    </>
                  )
                ) : (
                  <p className="meta" style={{ marginTop: "1.2rem" }}>
                    Awaiting execution
                  </p>
                )}
              </article>
            );
          })}
        </div>
      </section>

      <DecisionTree
        source={isCustom ? "chat" : "catalogue"}
        instanceId={isCustom ? "custom" : selectedId}
        formulation={
          requirements?.formulation ||
          (selectedId === "falcon-demo-v1"
            ? "maxcut"
            : selectedId === "falcon-bv-v1"
              ? "bv"
              : null)
        }
        compiler={
          problem?.compiler ??
          requirements?.compiler ??
          (isCustom ? null : "catalogue")
        }
        sizeN={
          typeof requirements?.size_n === "number"
            ? requirements.size_n
            : typeof problem?.n === "number"
              ? problem.n
              : typeof result?.n === "number"
                ? result.n
                : null
        }
        laneFits={
          requirements
            ? {
                cpu: requirements.cpu_fit,
                gpu: requirements.gpu_fit,
                qpu: requirements.qpu_fit,
              }
            : null
        }
        lanes={result?.results?.map((lane) => ({
          device: lane.device,
          score: laneScore(lane),
          fit: lane.fit,
          quality: lane.quality,
          elapsed_ms: lane.elapsed_ms,
        }))}
        winnerDevice={result?.winner?.device ?? null}
        solved={Boolean(result?.solved || result?.winner?.solved)}
        solutionSummary={
          result?.solution || result?.winner?.solution
            ? formatSolution(result.solution ?? result.winner?.solution)
            : null
        }
      />
    </div>
  );
}
