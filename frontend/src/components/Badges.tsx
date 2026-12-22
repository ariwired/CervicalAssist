import { AlertTriangle, CheckCircle2, CircleDot, HelpCircle, Users } from "lucide-react";
import type { ClassName, Priority } from "../api/types";
import { PRIORITY_LABEL, agreementText } from "../lib/format";

const PRIORITY_STYLE: Record<Priority, string> = {
  prioritaria: "bg-priority-bg text-priority border-priority",
  inconclusiva: "bg-inconclusive-bg text-inconclusive border-inconclusive",
  rotina: "bg-routine-bg text-routine border-routine",
};

const PRIORITY_ICON = { prioritaria: AlertTriangle, inconclusiva: HelpCircle, rotina: CircleDot };

/** Etiqueta de prioridade; na forma compacta, o texto fica só para leitores de tela. */
export function PriorityBadge({ priority, compact = false }: { priority: Priority; compact?: boolean }) {
  const Icon = PRIORITY_ICON[priority];
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-semibold ${PRIORITY_STYLE[priority]}`}
      data-priority={priority}
    >
      <Icon aria-hidden="true" size={14} />
      {compact ? <span className="sr-only">{PRIORITY_LABEL[priority]}</span> : PRIORITY_LABEL[priority]}
    </span>
  );
}

/** Etiqueta da classe sugerida. */
export function ClassBadge({ name }: { name: ClassName }) {
  return (
    <span className="inline-flex items-center rounded border border-line bg-panel px-1.5 py-0.5 text-xs font-semibold text-ink">
      {name}
    </span>
  );
}

/** Número de redes que concordam, com destaque quando há divergência. */
export function AgreementBadge({ agreement, total }: { agreement: number; total: number }) {
  const unanimous = agreement === total;
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium ${
        unanimous
          ? "border-line bg-panel text-ink"
          : "border-inconclusive bg-inconclusive-bg text-inconclusive"
      }`}
    >
      {unanimous ? <Users aria-hidden="true" size={14} /> : <AlertTriangle aria-hidden="true" size={14} />}
      {agreementText(agreement, total)}
    </span>
  );
}

/** Marca das análises já revisadas. */
export function ReviewedMark({ reviewed }: { reviewed: boolean }) {
  if (!reviewed) return null;
  return (
    <span className="inline-flex items-center gap-1 text-xs font-medium text-positive">
      <CheckCircle2 aria-hidden="true" size={14} />
      Revisada
    </span>
  );
}
