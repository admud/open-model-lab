const phases = [
  "Trace every generated token",
  "Operate an inference server",
  "Measure speed, memory, and cost",
  "Build the application plane",
  "Add retrieval and safe tools",
  "Evaluate, load test, and scale",
];

export default function Home() {
  return (
    <main className="min-h-screen bg-[#09090b] px-6 py-20 text-zinc-100 sm:px-10">
      <div className="mx-auto max-w-5xl">
        <p className="mb-5 font-mono text-sm uppercase tracking-[0.24em] text-emerald-400">
          Open-source AI systems curriculum
        </p>
        <h1 className="max-w-4xl text-5xl font-semibold tracking-tight sm:text-7xl">
          Build the system around the model.
        </h1>
        <p className="mt-7 max-w-2xl text-lg leading-8 text-zinc-400">
          Open Model Lab follows an open-weights model from a transparent
          token-generation loop to reliable, evaluated, distributed inference.
          Every optimization must earn its place with measurements.
        </p>

        <div className="mt-14 grid gap-px overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-800 sm:grid-cols-2 lg:grid-cols-3">
          {phases.map((phase, index) => (
            <div className="bg-zinc-950 p-6" key={phase}>
              <span className="font-mono text-xs text-emerald-400">
                {String(index + 1).padStart(2, "0")}
              </span>
              <h2 className="mt-8 text-lg font-medium">{phase}</h2>
            </div>
          ))}
        </div>

        <div className="mt-12 flex flex-col gap-4 border-t border-zinc-800 pt-8 text-sm sm:flex-row sm:items-center sm:justify-between">
          <p className="text-zinc-500">Foundation scaffold · experiments begin next</p>
          <a
            className="font-medium text-emerald-400 transition hover:text-emerald-300"
            href="https://github.com/admud/open-model-lab"
          >
            Follow the build on GitHub →
          </a>
        </div>
      </div>
    </main>
  );
}
