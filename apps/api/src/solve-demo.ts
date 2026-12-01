const SOLVER_URL = process.env.SOLVER_URL ?? "http://127.0.0.1:4500";

async function main() {
  const problem = await fetch(`${SOLVER_URL}/v1/problem`).then((r) => r.json());
  console.log("Problem:", problem.name, `(n=${problem.n}, edges=${problem.edge_count})`);
  const solved = await fetch(`${SOLVER_URL}/v1/solve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ devices: ["cpu", "gpu", "qpu"] }),
  }).then((r) => r.json());
  console.log(JSON.stringify(solved, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
