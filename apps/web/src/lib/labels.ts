/** User-facing textbook labels — keep vendor / hardware strategy language out of the UI. */

export const METHOD_LABELS = {
  cpu: {
    id: "classical",
    title: "Classical",
    subtitle: "Exact and sequential algorithms",
  },
  gpu: {
    id: "parallel",
    title: "Parallel",
    subtitle: "Batch and data-parallel search",
  },
  qpu: {
    id: "quantum",
    title: "Quantum",
    subtitle: "Circuit and oracle methods",
  },
} as const;

export type MethodKey = keyof typeof METHOD_LABELS;

export function methodLabel(device: string | null | undefined): string {
  const key = (device || "").toLowerCase() as MethodKey;
  return METHOD_LABELS[key]?.title ?? (device ? String(device) : "—");
}

export function approachLabel(key: string): string {
  const k = key.toLowerCase();
  if (k === "cpu" || k === "host" || k === "classical") return "Classical";
  if (k === "gpu" || k === "accelerator" || k === "parallel") return "Parallel";
  if (k === "qpu" || k === "quantum") return "Quantum";
  return key;
}

export function displayBackend(device: string, backend?: string | null): string {
  const title = methodLabel(device);
  const key = (device || "").toLowerCase();
  if (!backend) {
    if (key === "gpu") return `${title} · batch evaluation`;
    if (key === "qpu") return `${title} · circuit method`;
    return `${title} · exact / sequential method`;
  }

  if (/radeon|geforce|rusticl|opencl|nvidia|cuda|rocm|llvm|drm|graphics|platform|phoenix/i.test(backend)) {
    if (key === "gpu") return `${title} · batch evaluation`;
    if (key === "qpu") return `${title} · circuit method`;
    return `${title} · exact / sequential method`;
  }

  let cleaned = backend
    .replace(/qiskit[- ]?aer/gi, "circuit method")
    .replace(/\bhost\s*·\s*/gi, "")
    .replace(/\b(CPU|GPU|QPU)\b/gi, "")
    .replace(/bedrock|anthropic/gi, "")
    .replace(/[·|]+\s*/g, " · ")
    .replace(/\s{2,}/g, " ")
    .replace(/^[\s·|/,-]+|[\s·|/,-]+$/g, "")
    .trim();

  if (!cleaned) {
    if (key === "gpu") cleaned = "batch evaluation";
    else if (key === "qpu") cleaned = "circuit method";
    else cleaned = "exact / sequential method";
  }

  if (cleaned.toLowerCase().startsWith(title.toLowerCase())) return cleaned;
  return `${title} · ${cleaned}`;
}

export function displayCompiler(compiler?: string | null): string | null {
  if (!compiler) return null;
  if (compiler === "llm") return "language-model compile";
  if (compiler === "heuristic") return "heuristic compile";
  if (compiler === "catalogue") return "catalogue instance";
  return compiler;
}
