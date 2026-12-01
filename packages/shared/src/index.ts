export type DeviceLane = "cpu" | "gpu" | "qpu";

export interface SolveLaneResult {
  device: DeviceLane | string;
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
}

export interface SolveResponse {
  instance: string;
  n: number;
  results: SolveLaneResult[];
  winner: {
    device: string;
    cut_value: number;
    bitstring?: number[];
    partition?: { S: number[]; V_minus_S: number[] };
    backend?: string;
  } | null;
}

export const DEMO_INSTANCE = "falcon-demo-v1";
