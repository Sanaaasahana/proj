export function App() {
  return (
    <>
      <header className="masthead">
        <span className="wordmark">EdgeForge</span>
      </header>
      <main className="content">
        <h1>Fit vision models to edge hardware</h1>
        <p>
          EdgeForge compiles, benchmarks and deploys ONNX vision models on the devices you
          connect, and reports what each one really measures.
        </p>
        <section aria-labelledby="status-heading" className="notice">
          <h2 id="status-heading">The web interface is not ready yet</h2>
          <p>
            Devices, models and benchmark results will appear here. Until then, use the{" "}
            <code>edgeforge</code> command-line tool.
          </p>
        </section>
      </main>
    </>
  );
}
