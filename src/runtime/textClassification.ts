import { pipeline } from '@huggingface/transformers';

export type RuntimePreference = 'webgpu' | 'wasm';

export type TextClassificationResult = {
  label: string;
  score: number;
  runtime: RuntimePreference;
  coldLoadMs: number;
  inferenceMs: number;
};

type SentimentPipeline = (input: string) => Promise<unknown>;

type CachedPipeline = {
  runtime: RuntimePreference;
  classifier: SentimentPipeline;
  coldLoadMs: number;
};

const modelId = 'Xenova/distilbert-base-uncased-finetuned-sst-2-english';
const classifiers = new Map<RuntimePreference, Promise<CachedPipeline>>();

function firstClassification(output: unknown): { label: string; score: number } {
  if (!Array.isArray(output) || output.length === 0) {
    throw new Error('Unexpected model output: expected a non-empty array.');
  }

  const [first] = output;

  if (
    typeof first !== 'object' ||
    first === null ||
    !('label' in first) ||
    !('score' in first) ||
    typeof first.label !== 'string' ||
    typeof first.score !== 'number'
  ) {
    throw new Error('Unexpected model output: missing label or score.');
  }

  return { label: first.label, score: first.score };
}

async function loadClassifier(runtime: RuntimePreference): Promise<CachedPipeline> {
  const startedAt = performance.now();

  const classifier = (await pipeline('sentiment-analysis', modelId, {
    device: runtime,
  })) as SentimentPipeline;

  return {
    runtime,
    classifier,
    coldLoadMs: performance.now() - startedAt,
  };
}

async function getClassifier(runtime: RuntimePreference): Promise<CachedPipeline> {
  const existing = classifiers.get(runtime);

  if (existing) {
    return existing;
  }

  const created = loadClassifier(runtime);
  classifiers.set(runtime, created);
  return created;
}

export async function runTextClassification(input: string, runtime: RuntimePreference): Promise<TextClassificationResult> {
  const cached = await getClassifier(runtime);
  const startedAt = performance.now();
  const output = await cached.classifier(input);
  const inferenceMs = performance.now() - startedAt;
  const classification = firstClassification(output);

  return {
    ...classification,
    runtime: cached.runtime,
    coldLoadMs: cached.coldLoadMs,
    inferenceMs,
  };
}
