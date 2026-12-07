interface Props {
  onBegin: () => void;
}

export function Landing({ onBegin }: Props) {
  return (
    <div className="flex min-h-screen items-center justify-center bg-[#0A0A0A] px-6">
      <div className="max-w-xl text-left">
        <h1 className="text-2xl font-semibold tracking-wide text-[#F0F0F0]">
          ACOUSTIC KEYSTROKE INFERENCE
        </h1>

        <div className="mt-8 space-y-4 text-sm leading-relaxed text-[#F0F0F0]">
          <p className="text-[#666666]">Before you begin:</p>
          <p>Place your phone at a fixed distance from your keyboard.</p>
          <p>
            You must keep it at the exact same distance and angle during recording AND
            during prediction.
          </p>
          <p>
            The model learns the sound profile of your specific setup. Changing the
            distance will break prediction accuracy.
          </p>
        </div>

        <button
          onClick={onBegin}
          className="mt-10 cursor-pointer border border-[#222222] bg-[#111111] px-8 py-3 text-sm font-semibold tracking-[0.2em] text-[#F0F0F0] transition-colors hover:border-[hsl(78,100%,50%)] hover:text-[hsl(78,100%,50%)]"
        >
          BEGIN SETUP
        </button>
      </div>
    </div>
  );
}
