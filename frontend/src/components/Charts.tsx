import { useState } from "react";
import type { AnalysisResult, ClassName } from "../api/types";
import { MODEL_LABEL, contributionRows, contributionSentence, decimal, percent } from "../lib/format";

/** Barras com a probabilidade de cada classe. */
export function ProbabilityBars({
  probabilities,
  order,
  predicted,
}: {
  probabilities: Record<ClassName, number>;
  order: ClassName[];
  predicted: ClassName;
}) {
  return (
    <dl className="space-y-1.5">
      {order.map((name) => (
        <div key={name} className="grid grid-cols-[3.5rem_1fr_4rem] items-center gap-2 text-sm">
          <dt className={name === predicted ? "font-semibold" : "text-muted"}>{name}</dt>
          <dd className="h-4 rounded bg-line/40" aria-hidden="true">
            <div
              className={`h-4 rounded ${name === predicted ? "bg-accent" : "bg-muted/60"}`}
              style={{ width: `${Math.max(probabilities[name] * 100, 0.5)}%` }}
            />
          </dd>
          <dd className="text-right tabular-nums">{percent(probabilities[name])}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Classe e confiança de cada rede. */
export function BaseModelLine({ result }: { result: AnalysisResult }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
      {Object.entries(result.base_models).map(([key, model]) => (
        <li key={key}>
          <span className="text-muted">{MODEL_LABEL[key] ?? model.display_name}:</span>{" "}
          <span className="font-medium">{model.predicted_class}</span>{" "}
          <span className="tabular-nums text-muted">({percent(model.confidence)})</span>
        </li>
      ))}
    </ul>
  );
}

/** Contribuição de cada entrada do stacking para a classe escolhida. */
export function ContributionChart({ result }: { result: AnalysisResult }) {
  const [target, setTarget] = useState<ClassName>(result.ensemble.predicted_class);
  if (!result.contributions) {
    return <p className="text-sm text-muted">Explicação do ensemble indisponível para esta análise.</p>;
  }
  const rows = contributionRows(result, target);
  const scale = Math.max(...rows.map((r) => Math.abs(r.value)), 1e-9);
  const entry = result.contributions.by_class[target];
  return (
    <div className="space-y-3">
      <div role="group" aria-label="Classe explicada" className="flex flex-wrap gap-1">
        {result.class_order.map((name) => (
          <button
            key={name}
            type="button"
            className={`btn ${name === target ? "btn-primary" : ""}`}
            aria-pressed={name === target}
            onClick={() => setTarget(name)}
          >
            {name}
            {name === result.ensemble.predicted_class ? " (sugerida)" : ""}
          </button>
        ))}
      </div>
      <p className="text-sm">{contributionSentence(result, target)}</p>
      <table className="w-full text-sm">
        <caption className="sr-only">
          Contribuição de cada entrada para a pontuação da classe {target}, em ordem de magnitude
        </caption>
        <thead>
          <tr className="text-left text-xs text-muted">
            <th scope="col" className="pb-1 font-medium">
              Entrada
            </th>
            <th scope="col" className="pb-1 text-right font-medium">
              Valor
            </th>
            <th scope="col" className="pb-1 pl-3 font-medium">
              Contribuição
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const width = (Math.abs(row.value) / scale) * 50;
            const positive = row.value >= 0;
            return (
              <tr key={row.feature} className="border-t border-line/60">
                <th scope="row" className="py-1 pr-2 text-left font-normal">
                  {row.label}
                </th>
                <td className="py-1 text-right tabular-nums text-muted">{percent(row.input)}</td>
                <td className="py-1 pl-3">
                  <div className="flex items-center gap-2">
                    <div className="relative h-3 w-40 shrink-0 rounded bg-line/30" aria-hidden="true">
                      <div className="absolute inset-y-0 left-1/2 w-px bg-muted" />
                      <div
                        className={`absolute inset-y-0 rounded ${positive ? "bg-accent" : "bg-inconclusive"}`}
                        style={
                          positive
                            ? { left: "50%", width: `${width}%` }
                            : { right: "50%", width: `${width}%` }
                        }
                      />
                    </div>
                    <span className="tabular-nums">
                      {positive ? "+" : "−"}
                      {decimal(Math.abs(row.value))}
                    </span>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="text-xs text-muted">
        Cada contribuição é o coeficiente do ensemble multiplicado pelo valor da entrada. Termo constante:{" "}
        <span className="tabular-nums">{decimal(entry.intercept)}</span>. Soma (pontuação da classe):{" "}
        <span className="tabular-nums">{decimal(entry.logit)}</span>. Barras à direita aumentam a pontuação; à
        esquerda, reduzem.
      </p>
    </div>
  );
}
