# Problem 2: Secret Code (Bernstein–Vazirani)

## Layman version

There is a hidden 8-bit secret code. You may only ask a special yes/no question about it.
A normal computer must ask **8 times** (once per bit). A quantum circuit asks **once** and gets the whole code. Falcon scores `1000 / questions`, so **QPU wins**.

## Ideal solution

Quantum Bernstein–Vazirani: one oracle query.

## Falcon lanes

- CPU: n classical queries
- GPU: same n queries, batched on OpenCL
- QPU: 1-query BV circuit
