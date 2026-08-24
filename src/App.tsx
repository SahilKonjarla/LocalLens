import { useMemo, useState } from 'react';
import { runTextClassification, type RuntimePreference, type TextClassificationResult } from './runtime/textClassification';

type RunState =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'success'; result: TextClassificationResult }
  | { status: 'error'; message: string };

const defaultInput = 'Local inference in the browser is surprisingly practical and privacy friendly.';

function formatMs(value: number): string {
  return `${Math.round(value)} ms`;
}

export function App() {
  const [input, setInput] = useState(defaultInput);
  const [runtime, setRuntime] = useState<RuntimePreference>('webgpu');
  const [runState, setRunState] = useState<RunState>({ status: 'idle' });

  const webGpuAvailable = useMemo(() => 'gpu' in navigator, []);

  async function handleRun() {
    setRunState({ status: 'loading' });

    try {
      const result = await runTextClassification(input, runtime);
      setRunState({ status: 'success', result });
    } catch (error) {
      setRunState({
        status: 'error',
        message: error instanceof Error ? error.message : 'Unknown inference error',
      });
    }
  }

  return (
    <main className="shell">
      <section className="hero">
        <p className="eyebrow">LocalLens · Milestone 0 Runtime Spike</p>
        <h1>Browser-local text classification</h1>
        <p>
          This spike loads a small sentiment model in the browser, runs inference locally, and exposes runtime and timing details.
        </p>
      </section>

      <section className="grid">
        <article className="card">
          <h2>Runtime status</h2>
          <dl className="facts">
            <div>
              <dt>WebGPU detected</dt>
              <dd>{webGpuAvailable ? 'Yes' : 'No'}</dd>
            </div>
            <div>
              <dt>Selected runtime</dt>
              <dd>{runtime}</dd>
            </div>
            <div>
              <dt>Model</dt>
              <dd>Xenova/distilbert-base-uncased-finetuned-sst-2-english</dd>
            </div>
            <div>
              <dt>Privacy status</dt>
              <dd>Input is sent to the local browser runtime, not an inference backend.</dd>
            </div>
          </dl>
        </article>

        <article className="card">
          <h2>Inference Request</h2>
          <label className="field">
            Text to classify
            <textarea value={input} onChange={(event) => setInput(event.target.value)} rows={5} />
          </label>

          <label className="field">
            Runtime preference
            <select value={runtime} onChange={(event) => setRuntime(event.target.value as RuntimePreference)}>
              <option value="webgpu">WebGPU</option>
              <option value="wasm">WASM/CPU</option>
            </select>
          </label>

          <button disabled={runState.status === 'loading' || input.trim().length === 0} onClick={handleRun}>
            {runState.status === 'loading' ? 'Running locally…' : 'Run text classification'}
          </button>
        </article>
      </section>

      <section className="card resultCard">
        <h2>Result</h2>
        {runState.status === 'idle' && <p className="muted">Run the task to see classification output and timings.</p>}
        {runState.status === 'loading' && <p className="muted">Loading model and running inference in this browser tab…</p>}
        {runState.status === 'error' && <p className="error">{runState.message}</p>}
        {runState.status === 'success' && (
          <div className="resultGrid">
            <div>
              <span className="label">Label</span>
              <strong>{runState.result.label}</strong>
            </div>
            <div>
              <span className="label">Score</span>
              <strong>{runState.result.score.toFixed(4)}</strong>
            </div>
            <div>
              <span className="label">Cold load</span>
              <strong>{formatMs(runState.result.coldLoadMs)}</strong>
            </div>
            <div>
              <span className="label">Warm inference</span>
              <strong>{formatMs(runState.result.inferenceMs)}</strong>
            </div>
            <div>
              <span className="label">Actual runtime</span>
              <strong>{runState.result.runtime}</strong>
            </div>
          </div>
        )}
      </section>
    </main>
  );
}
