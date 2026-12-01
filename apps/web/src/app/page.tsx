import { SolveStudio } from "@/components/SolveStudio";

export default function HomePage() {
  return (
    <main>
      <p className="meta mono">BorelSigmaInc / Falcon</p>
      <h1 className="brand">Falcon</h1>
      <p className="lede">
        Sample workload: <strong>hybrid Max-Cut</strong> on a 10-vertex weighted graph.
        CPU finds the exact optimum; GPU runs OpenCL batch search; QPU runs QAOA. Falcon
        scores all three lanes and keeps the winner.
      </p>
      <SolveStudio />
    </main>
  );
}
