import { Minus, Plus, RotateCcw } from "lucide-react";
import { useCallback, useRef, useState } from "react";
import { assetUrl } from "../api/client";
import type { Analysis } from "../api/types";
import { MODEL_LABEL } from "../lib/format";

/** Zoom e deslocamento, em fração do lado do painel. */
interface View {
  scale: number;
  x: number;
  y: number;
}

const INITIAL: View = { scale: 1, x: 0, y: 0 };
const MIN_SCALE = 1;
const MAX_SCALE = 8;
const VIRIDIS = "linear-gradient(to right, #440154, #3b528b, #21918c, #5ec962, #fde725)";

/** Limita o zoom e impede que a imagem saia do painel. */
export function clampView(view: View): View {
  const scale = Math.min(MAX_SCALE, Math.max(MIN_SCALE, view.scale));
  const limit = (scale - 1) / 2;
  return {
    scale,
    x: Math.min(limit, Math.max(-limit, view.x)) + 0,
    y: Math.min(limit, Math.max(-limit, view.y)) + 0,
  };
}

/** Painel com zoom e deslocamento por ponteiro, roda do mouse ou teclado. */
function Panel({
  title,
  view,
  onChange,
  children,
}: {
  title: string;
  view: View;
  onChange: (update: (view: View) => View) => void;
  children: React.ReactNode;
}) {
  const drag = useRef<{ x: number; y: number; size: number } | null>(null);
  return (
    <figure className="min-w-0">
      <div
        role="img"
        aria-label={`${title}. Use + e − para zoom e as setas para mover.`}
        tabIndex={0}
        className="relative aspect-square cursor-grab touch-none overflow-hidden rounded border border-line bg-black"
        onWheel={(e) => onChange((v) => ({ ...v, scale: v.scale * (e.deltaY < 0 ? 1.2 : 1 / 1.2) }))}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, y: e.clientY, size: e.currentTarget.clientWidth };
        }}
        onPointerMove={(e) => {
          const start = drag.current;
          if (!start) return;
          const dx = (e.clientX - start.x) / start.size;
          const dy = (e.clientY - start.y) / start.size;
          drag.current = { ...start, x: e.clientX, y: e.clientY };
          onChange((v) => ({ ...v, x: v.x + dx, y: v.y + dy }));
        }}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        onKeyDown={(e) => {
          const step = 0.1;
          const moves: Record<string, (v: View) => View> = {
            "+": (v) => ({ ...v, scale: v.scale * 1.2 }),
            "=": (v) => ({ ...v, scale: v.scale * 1.2 }),
            "-": (v) => ({ ...v, scale: v.scale / 1.2 }),
            "0": () => INITIAL,
            ArrowLeft: (v) => ({ ...v, x: v.x + step }),
            ArrowRight: (v) => ({ ...v, x: v.x - step }),
            ArrowUp: (v) => ({ ...v, y: v.y + step }),
            ArrowDown: (v) => ({ ...v, y: v.y - step }),
          };
          const move = moves[e.key];
          if (move && (view.scale > 1 || !e.key.startsWith("Arrow"))) {
            e.preventDefault();
            e.stopPropagation();
            onChange(move);
          }
        }}
      >
        <div
          className="absolute inset-0"
          style={{ transform: `translate(${view.x * 100}%, ${view.y * 100}%) scale(${view.scale})` }}
        >
          {children}
        </div>
      </div>
      <figcaption className="mt-1 text-xs text-muted">{title}</figcaption>
    </figure>
  );
}

/** Imagem original, entrada das redes e mapa de cada rede, com zoom sincronizado. */
export function MapViewer({ analysis }: { analysis: Analysis }) {
  const [view, setView] = useState<View>(INITIAL);
  const [opacity, setOpacity] = useState(50);
  const [pure, setPure] = useState(false);
  const change = useCallback((update: (view: View) => View) => setView((v) => clampView(update(v))), []);
  const result = analysis.result;
  if (!result) return null;
  const imageClass = "absolute inset-0 h-full w-full select-none object-contain";
  const input = analysis.images.model_input ? assetUrl(analysis.images.model_input) : null;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <label className="flex items-center gap-2">
          Opacidade do mapa
          <input
            type="range"
            min={0}
            max={100}
            step={5}
            value={opacity}
            disabled={pure}
            onChange={(e) => setOpacity(Number(e.target.value))}
            aria-valuetext={`${opacity}%`}
          />
          <span className="w-10 tabular-nums">{opacity}%</span>
        </label>
        <label className="flex items-center gap-2">
          <input type="checkbox" checked={pure} onChange={(e) => setPure(e.target.checked)} />
          Mostrar só o mapa
        </label>
        <div className="flex items-center gap-1" role="group" aria-label="Zoom sincronizado">
          <button
            type="button"
            className="btn"
            aria-label="Reduzir zoom"
            onClick={() => change((v) => ({ ...v, scale: v.scale / 1.5 }))}
          >
            <Minus aria-hidden="true" size={16} />
          </button>
          <span className="w-12 text-center tabular-nums" aria-live="polite">
            {Math.round(view.scale * 100)}%
          </span>
          <button
            type="button"
            className="btn"
            aria-label="Aumentar zoom"
            onClick={() => change((v) => ({ ...v, scale: v.scale * 1.5 }))}
          >
            <Plus aria-hidden="true" size={16} />
          </button>
          <button type="button" className="btn" onClick={() => setView(INITIAL)}>
            <RotateCcw aria-hidden="true" size={16} />
            Restaurar
          </button>
        </div>
      </div>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <Panel title="Imagem original" view={view} onChange={change}>
          {analysis.images.original && (
            <img src={assetUrl(analysis.images.original)} alt="" draggable={false} className={imageClass} />
          )}
        </Panel>
        <Panel title="Entrada do modelo (após realce de contraste)" view={view} onChange={change}>
          {input && <img src={input} alt="" draggable={false} className={imageClass} />}
        </Panel>
        {Object.entries(result.maps).map(([key, info]) => {
          const name = MODEL_LABEL[key] ?? key;
          if (!info.available || !analysis.maps[key]) {
            return (
              <figure key={key} className="min-w-0">
                <div className="flex aspect-square items-center justify-center rounded border border-line bg-surface p-3 text-center text-xs text-muted">
                  {info.error ?? "Mapa indisponível para este modelo."}
                </div>
                <figcaption className="mt-1 text-xs text-muted">Mapa — {name}</figcaption>
              </figure>
            );
          }
          return (
            <Panel
              key={key}
              title={`Mapa — ${name} (classe ${info.target_class})`}
              view={view}
              onChange={change}
            >
              {input && !pure && <img src={input} alt="" draggable={false} className={imageClass} />}
              <img
                src={assetUrl(analysis.maps[key], { mode: "map" })}
                alt=""
                draggable={false}
                className={imageClass}
                style={{ opacity: pure ? 1 : opacity / 100 }}
              />
            </Panel>
          );
        })}
      </div>
      <div className="flex flex-wrap items-center gap-3 text-xs text-muted">
        <span>Menor influência</span>
        <span
          className="h-3 w-40 rounded"
          style={{ background: VIRIDIS }}
          role="img"
          aria-label="Escala de cores do mapa, do roxo (menor influência) ao amarelo (maior influência)"
        />
        <span>Maior influência</span>
      </div>
      <p className="card border-inconclusive bg-inconclusive-bg p-2 text-xs text-inconclusive">
        O mapa indica regiões da imagem que influenciaram cada modelo. Ele não demonstra que o modelo usou
        critérios morfológicos e não deve ser lido como marcação de lesão.
      </p>
    </div>
  );
}
