import { SolveStudio } from "@/components/SolveStudio";

export default function HomePage() {
  return (
    <main className="page">
      <section className="page-hero container">
        <p className="label label-12 c-40">Portfolio / Falcon</p>
        <h1 className="heading heading-56" style={{ marginTop: "2.4rem", maxWidth: "84rem" }}>
          One instance, three methods: <span>classical</span>, <span>parallel</span>,{" "}
          <span>quantum</span>
        </h1>
        <p className="p-18 c-60" style={{ marginTop: "2rem", maxWidth: "58rem" }}>
          Falcon is a thin-client programming studio. Catalogue instances or a free-text brief
          are compiled against system requirements, then solved with classical, parallel, and
          quantum methods. A shared score selects the leading approach.
        </p>
        <div className="hero-tags">
          {[
            "Classical · exact / sequential",
            "Parallel · batch search",
            "Quantum · circuit / oracle",
          ].map((tag) => (
            <span key={tag} className="label label-12 c-black">
              {tag}
            </span>
          ))}
        </div>
      </section>

      <section className="container">
        <SolveStudio />
      </section>
    </main>
  );
}
