import { clamp01, formatScore, scoreColor } from "../utils";

interface AttentionHeatmapProps {
  focus: number[] | null;
  score: number | null;
  threshold: number;
  windowLabel?: string | null;
}

export function AttentionHeatmap({ focus, score, threshold, windowLabel }: AttentionHeatmapProps) {
  const bins = focus && focus.length ? focus.slice(0, 32) : null;
  const color = scoreColor(score, threshold);
  return (
    <div className="cb-card p-4 sm:p-5" data-testid="attention-card">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-base font-medium text-cb-text">CloakBreak attention focus</h3>
        {windowLabel ? <p className="font-mono text-xs tabular-nums text-cb-muted">{windowLabel}</p> : null}
      </div>
      <div className="mt-4 flex h-40 items-end gap-[3px] rounded-lg border border-cb-border bg-cb-bg p-3" data-testid="attention-heatmap" aria-label="Attention values for the selected window">
        {bins ? (
          bins.map((value, index) => {
            const clipped = clamp01(Number.isFinite(value) ? value : 0);
            return (
              <div
                key={index}
                className="min-w-1 flex-1 rounded-sm transition-[height,background-color] duration-150"
                style={{
                  height: `${Math.max(3, clipped * 100)}%`,
                  backgroundColor: score == null ? "#7d8994" : color,
                  opacity: 0.35 + 0.65 * clipped,
                }}
                title={`bin ${index + 1}: ${clipped.toFixed(2)}`}
              />
            );
          })
        ) : (
          <div className="attention-empty" role="img" aria-label="Empty attention waveform">
            <svg viewBox="0 0 320 120" preserveAspectRatio="none" aria-hidden="true" focusable="false">
              {[88, 30, 18, 24, 12, 38, 20, 16, 10, 26, 14, 18, 12, 22, 16, 30].map((height, index) => (
                <rect key={index} x={index * 20 + 4} y={112 - height} width="10" height={height} rx="1" />
              ))}
            </svg>
            <span>Select a scored window to see its attention values.</span>
          </div>
        )}
      </div>
      <p className="mt-3 text-sm text-cb-muted">
        Where the model attended within the 2.5 s window. It shows model focus only, not which part is fake.
        {score != null ? ` Selected window score ${formatScore(score)}.` : ""}
      </p>
    </div>
  );
}
