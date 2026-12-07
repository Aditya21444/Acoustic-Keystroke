import { useRef, useState } from 'react';
import { uploadRecording, startTraining } from '../lib/api';

interface Props {
  onDone: () => void;
}

interface UploadItem {
  file: File;
  key: string;
}

export function Upload({ onDone }: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [keyLabel, setKeyLabel] = useState('');
  const [items, setItems] = useState<UploadItem[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const addItem = () => {
    const file = fileRef.current?.files?.[0];
    if (!file) {
      setError('Select a recording before adding it.');
      return;
    }
    const k = keyLabel.trim().toLowerCase();
    if (k.length !== 1) {
      setError('Enter exactly one character as the key label.');
      return;
    }
    setItems((prev) => [...prev, { file, key: k }]);
    setKeyLabel('');
    setError(null);
    if (fileRef.current) fileRef.current.value = '';
  };

  const removeItem = (idx: number) => {
    setItems((prev) => prev.filter((_, i) => i !== idx));
  };

  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      for (const it of items) {
        await uploadRecording(it.file, it.key);
      }
      const keys = [...new Set(items.map((i) => i.key))];
      await startTraining(keys, 25);
      onDone();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'upload failed');
      setBusy(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#0A0A0A] px-6 py-10">
      <div className="mx-auto max-w-2xl">
        <h1 className="text-xl font-semibold tracking-wide text-[#F0F0F0]">
          UPLOAD RECORDINGS
        </h1>
        <p className="mt-3 max-w-xl text-xs leading-relaxed text-[#666666]">
          Record each key ~25 times on your phone. Rename each file to the key it
          represents before uploading (e.g. a.mp4, b.mp4, d.mp4). Any audio format is
          accepted.
        </p>

        <div className="mt-8 flex flex-wrap items-center gap-3">
          <label className="cursor-pointer border border-[#222222] bg-[#111111] px-4 py-2 text-xs tracking-[0.15em] text-[#F0F0F0] transition-colors hover:border-[#666666]">
            SELECT FILE
            <input ref={fileRef} type="file" accept="audio/*,video/*" className="hidden" />
          </label>
          <input
            type="text"
            value={keyLabel}
            onChange={(e) => setKeyLabel(e.target.value.slice(0, 1))}
            onKeyDown={(e) => { if (e.key === 'Enter') addItem(); }}
            placeholder="key label"
            className="w-24 border border-[#222222] bg-[#111111] px-3 py-2 text-xs text-[#F0F0F0] placeholder-[#666666] focus:border-[hsl(78,100%,50%)] focus:outline-none"
          />
          <button
            onClick={addItem}
            className="cursor-pointer border border-[#222222] bg-[#111111] px-4 py-2 text-xs tracking-[0.15em] text-[#F0F0F0] transition-colors hover:border-[#666666]"
          >
            ADD
          </button>
        </div>

        {items.length > 0 && (
          <div className="mt-8 border border-[#222222]">
            {items.map((it, i) => (
              <div
                key={`${it.file.name}-${i}`}
                className="flex items-center justify-between border-b border-[#222222] bg-[#111111] px-4 py-2.5 text-xs last:border-b-0"
              >
                <span className="text-[#F0F0F0]">{it.file.name}</span>
                <span className="ml-4 text-[#666666]">→ {it.key}</span>
                <button
                  onClick={() => removeItem(i)}
                  className="ml-6 cursor-pointer text-[#666666] transition-colors hover:text-[#F0F0F0]"
                >
                  remove
                </button>
              </div>
            ))}
          </div>
        )}

        {error && <p role="alert" className="mt-4 text-xs text-[#F0F0F0]">{error}</p>}

        <button
          onClick={start}
          disabled={items.length < 2 || busy}
          className="mt-10 cursor-pointer border border-[#222222] bg-[#111111] px-8 py-3 text-sm font-semibold tracking-[0.2em] text-[#F0F0F0] transition-colors hover:border-[hsl(78,100%,50%)] hover:text-[hsl(78,100%,50%)] disabled:cursor-not-allowed disabled:opacity-30 disabled:hover:border-[#222222] disabled:hover:text-[#F0F0F0]"
        >
          {busy ? 'UPLOADING…' : 'START TRAINING'}
        </button>
      </div>
    </div>
  );
}
