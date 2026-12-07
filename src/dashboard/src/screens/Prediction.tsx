import { useCallback, useEffect, useRef, useState } from 'react';
import { AudioCapture } from '../lib/audio';
import type { KeyEvent, WordEntry } from '../lib/types';

const WORD_GAP_MS = 1500;

function topAlternates(events: KeyEvent[], maxAlts = 2): string[] {
  if (events.length === 0) return [];
  const perPos = events.map((e) => e.candidates.slice(0, 2));
  const combos: { word: string; prob: number }[] = [{ word: '', prob: 1 }];

  for (const options of perPos) {
    const next: { word: string; prob: number }[] = [];
    for (const combo of combos) {
      for (const opt of options) {
        next.push({
          word: combo.word + opt.key,
          prob: combo.prob * (opt.confidence / 100),
        });
      }
    }
    next.sort((x, y) => y.prob - x.prob);
    combos.length = 0;
    combos.push(...next.slice(0, 8));
  }

  const primary = combos[0]?.word ?? '';
  return combos
    .slice(1)
    .map((c) => c.word)
    .filter((w) => w !== primary)
    .slice(0, maxAlts);
}

export function Prediction() {
  const captureRef = useRef<AudioCapture | null>(null);
  const pendingRef = useRef<KeyEvent[]>([]);
  const gapTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const wordCounterRef = useRef(0);

  const [listening, setListening] = useState(false);
  const [rms, setRms] = useState(0);
  const [threshold, setThreshold] = useState(0.08);
  const [lastEvent, setLastEvent] = useState<KeyEvent | null>(null);
  const [currentWord, setCurrentWord] = useState<KeyEvent[]>([]);
  const [transcript, setTranscript] = useState<WordEntry[]>([]);
  const [flash, setFlash] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const commitWord = useCallback(() => {
    const events = pendingRef.current;
    pendingRef.current = [];
    setCurrentWord([]);
    if (events.length === 0) return;

    const primary = events.map((e) => e.top.key).join('');
    const avgConfidence =
      events.reduce((s, e) => s + e.top.confidence, 0) / events.length;

    setTranscript((prev) => [
      ...prev,
      {
        id: ++wordCounterRef.current,
        primary,
        alternates: topAlternates(events),
        avgConfidence,
      },
    ]);
  }, []);

  const handleOnset = useCallback(
    (ev: KeyEvent) => {
      pendingRef.current = [...pendingRef.current, ev];
      setCurrentWord(pendingRef.current);
      setLastEvent(ev);
      setFlash(true);
      setTimeout(() => setFlash(false), 120);

      if (gapTimerRef.current) clearTimeout(gapTimerRef.current);
      gapTimerRef.current = setTimeout(commitWord, WORD_GAP_MS);
    },
    [commitWord],
  );

  useEffect(() => {
    const cap = new AudioCapture();
    captureRef.current = cap;
    cap.onOnset = handleOnset;
    cap.onLevel = setRms;
    cap.onError = (err) => setError(err.message);
    cap.start()
      .then(() => { setListening(true); setError(null); })
      .catch((err: unknown) => {
        setListening(false);
        setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      cap.stop();
      if (gapTimerRef.current) clearTimeout(gapTimerRef.current);
    };
  }, [handleOnset]);

  useEffect(() => {
    if (captureRef.current) captureRef.current.threshold = threshold;
  }, [threshold]);

  const clearAll = () => {
    pendingRef.current = [];
    setCurrentWord([]);
    setTranscript([]);
    setLastEvent(null);
    setError(null);
  };

  const levelPct = Math.min(100, (rms / 0.15) * 100);
  const thresholdPct = Math.min(100, (threshold / 0.15) * 100);
  const runnersUp = lastEvent?.candidates.slice(1, 4) ?? [];

  return (
    <div className="flex min-h-screen flex-col bg-[#0A0A0A]">
      {/* top strip */}
      <div className="flex items-center gap-6 border-b border-[#222222] px-6 py-3">
        <span className="flex items-center gap-2 text-xs tracking-[0.2em]">
          <span
            className={`inline-block h-2 w-2 rounded-full ${
              listening ? 'bg-[hsl(78,100%,50%)]' : 'bg-[#666666]'
            }`}
          />
          <span className={listening ? 'text-[hsl(78,100%,50%)]' : 'text-[#666666]'}>
            {listening ? 'LISTENING' : 'STANDBY'}
          </span>
        </span>

        <div className="relative h-1 flex-1 bg-[#222222]">
          <div
            className="absolute inset-y-0 left-0 bg-[#666666]"
            style={{ width: `${levelPct}%` }}
          />
          <div
            className="absolute inset-y-[-3px] w-px bg-[hsl(78,100%,50%)]"
            style={{ left: `${thresholdPct}%` }}
          />
        </div>
      </div>

      {/* main 3 columns */}
      <div className="mx-auto grid w-full max-w-[1500px] flex-1 grid-cols-1 md:grid-cols-3">
        {/* LEFT — LAST KEY */}
        <section className="border-b border-[#222222] px-6 py-6 md:border-b-0 md:border-r">
          <h2 className="text-[10px] tracking-[0.25em] text-[#666666]">LAST KEY</h2>

          <div className="mt-6">
            {lastEvent ? (
              <>
                <div
                  className={`text-[96px] leading-none font-semibold transition-colors duration-100 ${
                    flash ? 'text-[#F0F0F0]' : 'text-[hsl(78,100%,50%)]'
                  }`}
                >
                  {lastEvent.top.key}
                </div>
                <div className="mt-2 text-xs text-[#666666]">
                  {lastEvent.top.confidence.toFixed(1)}%
                </div>

                <div className="mt-8 space-y-3">
                  {runnersUp.map((r) => (
                    <div key={r.key} className="flex items-center gap-3">
                      <span className="w-4 text-sm text-[#F0F0F0]">{r.key}</span>
                      <div className="h-1 flex-1 bg-[#222222]">
                        <div
                          className="h-full bg-[#666666]"
                          style={{ width: `${Math.max(0, Math.min(100, r.confidence))}%` }}
                        />
                      </div>
                      <span className="w-12 text-right text-[10px] text-[#666666]">
                        {r.confidence.toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <div className="text-[96px] leading-none font-semibold text-[#222222]">?</div>
            )}
          </div>
        </section>

        {/* CENTER — CURRENT WORD */}
        <section className="border-b border-[#222222] px-6 py-6 md:border-b-0 md:border-r">
          <h2 className="text-[10px] tracking-[0.25em] text-[#666666]">CURRENT WORD</h2>

          <div className="mt-6 flex flex-wrap items-end gap-1">
            {currentWord.map((ev) => (
              <div key={ev.id} className="flex flex-col items-center">
                <span className="text-4xl font-semibold text-[#F0F0F0]">
                  {ev.top.key}
                </span>
                <span className="mt-1 text-[9px] text-[#666666]">
                  {ev.top.confidence.toFixed(0)}%
                </span>
              </div>
            ))}
            <span className="ml-1 inline-block h-8 w-[2px] animate-pulse bg-[hsl(78,100%,50%)]" />
          </div>
        </section>

        {/* RIGHT — TRANSCRIPT */}
        <section className="px-6 py-6">
          <h2 className="text-[10px] tracking-[0.25em] text-[#666666]">TRANSCRIPT</h2>

          <div className="mt-6 max-h-[60vh] space-y-5 overflow-y-auto pr-2">
            {transcript.length === 0 && (
              <p className="text-xs text-[#666666]">
                Words appear here after a short pause in typing.
              </p>
            )}
            {transcript.map((w) => (
              <div key={w.id}>
                <div className="text-2xl font-semibold text-[#F0F0F0]">{w.primary}</div>
                {w.alternates.length > 0 && (
                  <div className="mt-1 text-[10px] text-[#666666]">
                    {w.alternates.join(' · ')}
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* bottom strip */}
      <div className="flex items-center justify-between border-t border-[#222222] px-6 py-3">
        <button
          onClick={clearAll}
          className="cursor-pointer border border-[#222222] bg-[#111111] px-4 py-2 text-xs tracking-[0.15em] text-[#F0F0F0] transition-colors hover:border-[#666666]"
        >
          CLEAR
        </button>

        <div className="flex items-center gap-4">
          <span className="text-[10px] tracking-[0.25em] text-[#666666]">
            SENSITIVITY {threshold.toFixed(2)}
          </span>
          <input
            type="range"
            min={0.02}
            max={0.2}
            step={0.01}
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
            className="w-40 cursor-pointer accent-[hsl(78,100%,50%)]"
          />
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="border-t border-[#222222] bg-[#111111] px-6 py-2 text-[10px] tracking-[0.15em] text-[#666666]"
        >
          {error}
        </div>
      )}
    </div>
  );
}
