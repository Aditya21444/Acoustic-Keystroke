import type { Prediction } from './types';

export const API_URL = `http://${window.location.hostname}:5050`;

async function assertOk(response: Response, action: string): Promise<Response> {
  if (!response.ok) {
    const detail = await response.text().catch(() => '');
    throw new Error(`${action} failed (${response.status})${detail ? `: ${detail}` : ''}`);
  }
  return response;
}

export async function uploadRecording(file: File, key: string): Promise<void> {
  const form = new FormData();
  form.append('file', file);
  form.append('key', key);
  await assertOk(
    await fetch(`${API_URL}/api/upload`, { method: 'POST', body: form }),
    `Upload ${file.name}`,
  );
}

export async function startTraining(keys: string[], presses = 25): Promise<void> {
  await assertOk(
    await fetch(`${API_URL}/api/train`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ keys, presses }),
    }),
    'Training request',
  );
}

export function openTrainProgressStream(): EventSource {
  return new EventSource(`${API_URL}/api/train/progress`);
}

export async function classifyClip(rawPCM: ArrayBuffer): Promise<Prediction[]> {
  const response = await assertOk(
    await fetch(`${API_URL}/api/classify`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/octet-stream' },
      body: rawPCM,
    }),
    'Classification',
  );
  const data = (await response.json()) as { predictions: Prediction[] };
  if (!Array.isArray(data.predictions) || data.predictions.length === 0) {
    throw new Error('Classification returned no predictions');
  }
  return data.predictions
    .map((p) => ({ key: p.key, confidence: p.confidence }))
    .sort((a, b) => b.confidence - a.confidence);
}
