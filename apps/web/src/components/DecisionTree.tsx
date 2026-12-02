"use client";

import type { ReactNode } from "react";
import { METHOD_LABELS, displayCompiler, methodLabel } from "@/lib/labels";

type LaneScore = {
  device: string;
  score?: number | null;
  fit?: number | null;
  quality?: number | null;
  elapsed_ms?: number | null;
};

type DecisionTreeProps = {
  source: "catalogue" | "chat";
  instanceId?: string | null;
  formulation?: string | null;
  compiler?: string | null;
  sizeN?: number | null;
  laneFits?: { cpu?: number; gpu?: number; qpu?: number } | null;
  lanes?: LaneScore[];
  winnerDevice?: string | null;
  solved?: boolean;
  solutionSummary?: string | null;
};

type NodeState = "idle" | "active" | "winner" | "muted";

function nodeClass(state: NodeState) {
  return `tree-node tree-node-${state}`;
}

function Branch({
  label,
  active,
  children,
}: {
  label: string;
  active?: boolean;
  children: ReactNode;
}) {
  return (
    <div className={`tree-branch ${active ? "active" : ""}`}>
      <p className={`label label-12 ${active ? "c-blue" : "c-40"}`}>{label}</p>
      <div className="tree-branch-children">{children}</div>
    </div>
  );
}

const FORMULATIONS = [
  { id: "route", label: "Route / TSP" },
  { id: "maxcut", label: "Max-Cut" },
  { id: "bv", label: "Bernstein–Vazirani" },
  { id: "schedule", label: "Schedule" },
  { id: "knapsack", label: "Knapsack" },
  { id: "linear", label: "Linear system" },
  { id: "search", label: "Search" },
] as const;

export function DecisionTree({
  source,
  instanceId,
  formulation,
  compiler,
  sizeN,
  laneFits,
  lanes,
  winnerDevice,
  solved,
  solutionSummary,
}: DecisionTreeProps) {
  const activeFormulation = (formulation || "").toLowerCase();
  const hasCompile = Boolean(formulation || compiler);
  const hasLanes = Boolean(lanes && lanes.length);
  const winner = (winnerDevice || "").toLowerCase();
  const compilerLabel = displayCompiler(compiler);

  const laneMeta = (device: "cpu" | "gpu" | "qpu") => {
    const row = lanes?.find((l) => l.device === device);
    const fit =
      row?.fit ??
      (device === "cpu"
        ? laneFits?.cpu
        : device === "gpu"
          ? laneFits?.gpu
          : laneFits?.qpu);
    const score = row?.score;
    let state: NodeState = "idle";
    if (winner === device) state = "winner";
    else if (hasLanes && row) state = "active";
    else if (typeof fit === "number") state = "active";
    else if (hasCompile) state = "muted";
    return { fit, score, state, elapsed: row?.elapsed_ms, quality: row?.quality };
  };

  const classical = laneMeta("cpu");
  const parallel = laneMeta("gpu");
  const quantum = laneMeta("qpu");

  return (
    <section className="panel decision-tree" aria-label="Decision making tree">
      <div className="section-kicker" style={{ marginBottom: "1.6rem" }}>
        <span className="label label-12 c-40">05</span>
        <span className="line" />
        <span className="label label-12 c-black">Decision tree</span>
      </div>
      <p className="p-18 c-60" style={{ maxWidth: "64rem", marginBottom: "2.4rem" }}>
        Active path for this brief: how the instance was formulated, how each method fits the
        requirements, and which result leads on the shared score.
      </p>

      <div className="tree-root">
        <div className={nodeClass("active")}>
          <span className="label label-12 c-40">01 · Input</span>
          <strong>{source === "chat" ? "Chat brief" : "Catalogue instance"}</strong>
          <p className="meta mono" style={{ margin: 0 }}>
            {source === "chat"
              ? "custom · free-text"
              : instanceId
                ? `instance=${instanceId}`
                : "catalogue"}
          </p>
        </div>

        <div className="tree-connector" aria-hidden />

        <div className="tree-row">
          <Branch label="Compile path" active={hasCompile || source === "chat"}>
            <div
              className={nodeClass(
                compiler === "llm" ? "active" : hasCompile ? "muted" : "idle",
              )}
            >
              <span className="label label-12 c-40">02a · Model</span>
              <strong>Language-model compile</strong>
              <p className="meta mono" style={{ margin: 0 }}>
                {compiler === "llm"
                  ? "active"
                  : compiler === "heuristic"
                    ? "skipped / fallback"
                    : "awaiting compile"}
              </p>
            </div>
            <div
              className={nodeClass(
                compiler === "heuristic" ? "active" : hasCompile ? "muted" : "idle",
              )}
            >
              <span className="label label-12 c-40">02b · Heuristic</span>
              <strong>Keyword compile</strong>
              <p className="meta mono" style={{ margin: 0 }}>
                {compiler === "heuristic" ? "active fallback" : "standby"}
              </p>
            </div>
          </Branch>
        </div>

        <div className="tree-connector" aria-hidden />

        <div className={nodeClass(hasCompile ? "active" : "idle")}>
          <span className="label label-12 c-40">03 · Formulation</span>
          <strong>
            {activeFormulation
              ? FORMULATIONS.find((f) => f.id === activeFormulation)?.label ||
                activeFormulation
              : "Not compiled yet"}
          </strong>
          <p className="meta mono" style={{ margin: 0 }}>
            {typeof sizeN === "number" ? `n=${sizeN}` : "n=—"}
            {compilerLabel ? ` · ${compilerLabel}` : ""}
          </p>
        </div>

        <div className="tree-connector" aria-hidden />

        <div className="tree-row formulations">
          {FORMULATIONS.map((item) => {
            const active = item.id === activeFormulation;
            return (
              <div
                key={item.id}
                className={nodeClass(active ? "active" : hasCompile ? "muted" : "idle")}
              >
                <span className="label label-12 c-40">{item.id}</span>
                <strong>{item.label}</strong>
              </div>
            );
          })}
        </div>

        <div className="tree-connector" aria-hidden />

        <div className="tree-row lanes">
          {(
            [
              ["cpu", METHOD_LABELS.cpu.title, classical],
              ["gpu", METHOD_LABELS.gpu.title, parallel],
              ["qpu", METHOD_LABELS.qpu.title, quantum],
            ] as const
          ).map(([id, title, meta]) => (
            <div key={id} className={nodeClass(meta.state)}>
              <span className="label label-12 c-40">04 · {title}</span>
              <strong>{METHOD_LABELS[id].subtitle}</strong>
              <p className="meta mono" style={{ margin: 0 }}>
                {typeof meta.fit === "number" ? `fit=${meta.fit.toFixed(3)}` : "fit=—"}
                {typeof meta.score === "number" ? ` · score=${meta.score.toFixed(3)}` : ""}
                {typeof meta.elapsed === "number" ? ` · ${meta.elapsed} ms` : ""}
              </p>
              {meta.state === "winner" ? (
                <p className="label label-12 c-blue" style={{ marginTop: "0.8rem" }}>
                  Leading method
                </p>
              ) : null}
            </div>
          ))}
        </div>

        <div className="tree-connector" aria-hidden />

        <div className={nodeClass(winner ? "winner" : hasLanes ? "active" : "idle")}>
          <span className="label label-12 c-40">05 · Decision</span>
          <strong>
            {winner
              ? `Leading result · ${methodLabel(winner)}`
              : hasCompile
                ? "Awaiting method scores"
                : "Compile a brief to activate the tree"}
          </strong>
          <p className="meta mono" style={{ margin: 0 }}>
            score = 1000 × fit × quality / (1 + seconds)
          </p>
          {solved ? (
            <p className="label label-12 c-blue" style={{ marginTop: "0.8rem" }}>
              Solved
            </p>
          ) : null}
          {solutionSummary ? (
            <p className="meta" style={{ marginTop: "0.8rem", marginBottom: 0 }}>
              {solutionSummary}
            </p>
          ) : null}
        </div>
      </div>
    </section>
  );
}
