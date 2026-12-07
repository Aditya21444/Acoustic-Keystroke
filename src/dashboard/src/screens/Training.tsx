import { useEffect, useRef, useState } from 'react';
import { openTrainProgressStream } from '../lib/api';

interface Props {
  onDone: () => void;
}

export function Training({ onDone }: Props) {
  const [msg, setMsg] = useState('connecting…');
  const [pct, setPct] = useState(0);
  const doneRef = useRef(false);

  useEffect(() => {
    const es = openTrainProgressStream();
    es.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data) as { msg?: string; pct?: number };
        if (typeof data.msg === 'string') setMsg(data.msg);
        if (typeof data.pct === 'number') {
          setPct(Math.min(100, Math.max(0, data.pct)));
        }
        const isDone =
          data.pct === 100 ||
          (typeof data.msg === 'string' && data.msg.trim().toLowerCase() === 'done!');
        if (isDone && !doneRef.current) {
          doneRef.current = true;
          es.close();
          setTimeout(onDone, 400);
        }
      } catch {
        // ignore malformed messages
      }
    };
    es.onerror = () => {
      setMsg('connection lost — is the server running?');
    };
    return () => es.close();
  }, [onDone]);

  return (
    <div className="flex min-h-screen items-center justify-center bg-[#0A0A0A] px-6">
      <div className="w-full max-w-md">
        <h1 className="text-xl font-semibold tracking-wide text-[#F0F0F0]">TRAINING</h1>

        <p className="mt-6 min-h-5 text-sm text-[#F0F0F0]" role="status" aria-live="polite">
          {msg}
        </p>

        <div
          className="mt-4 h-1.5 w-full bg-[#222222]"
          role="progressbar"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(pct)}
          aria-label="Training progress"
        >
          <div
            className="h-full bg-[hsl(78,100%,50%)] transition-[width] duration-200"
            style={{ width: `${pct}%` }}
          />
        </div>
        <p className="mt-2 text-right text-xs tabular-nums text-[#666666]">
          {Math.round(pct)}%
        </p>
      </div>
    </div>
  );
}
