/** Rótulos e formatos exibidos na interface. */

import type { AnalysisResult, ClassName, Priority, ReviewStatus } from "../api/types";

/** Classe por extenso. */
export const CLASS_LABEL: Record<ClassName, string> = {
  HSIL: "HSIL — lesão de alto grau",
  LSIL: "LSIL — lesão de baixo grau",
  NILM: "NILM — negativo para lesão",
};

/** Nome de cada prioridade. */
export const PRIORITY_LABEL: Record<Priority, string> = {
  prioritaria: "Revisão prioritária",
  inconclusiva: "Inconclusiva",
  rotina: "Rotina",
};

/** Nome de cada situação de revisão. */
export const REVIEW_STATUS_LABEL: Record<ReviewStatus, string> = {
  pendente: "Pendente",
  em_revisao: "Em revisão",
  concluida: "Concluída",
};

/** Nome de cada evento de auditoria. */
export const EVENT_LABEL: Record<string, string> = {
  caso_criado: "Caso criado",
  analise_criada: "Análise criada",
  analise_falhou: "Falha na análise",
  revisao_registrada: "Revisão registrada",
  relatorio_gerado: "Relatório gerado",
};

/** Nome de cada classificador. */
export const MODEL_LABEL: Record<string, string> = {
  resnet50: "ResNet50",
  efficientnet: "EfficientNet-B0",
  efficientnet_b0: "EfficientNet-B0",
  vit: "ViT-B/16",
  vit_b16: "ViT-B/16",
  stacking: "Ensemble",
};

/** Nome de cada conjunto de avaliação. */
export const DATASET_LABEL: Record<string, string> = {
  test: "Teste interno (agregado)",
  "test:herlev": "Teste interno — Herlev",
  "test:sipakmed": "Teste interno — SIPaKMeD",
  cric: "Externo — CRIC",
};

const percentFormat = new Intl.NumberFormat("pt-BR", {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});
const numberFormat = new Intl.NumberFormat("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const dateFormat = new Intl.DateTimeFormat("pt-BR", { dateStyle: "short", timeStyle: "short" });

/** Porcentagem com uma casa, ou travessão se não houver valor. */
export function percent(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : percentFormat.format(value);
}

/** Número com duas casas, ou travessão se não houver valor. */
export function decimal(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : numberFormat.format(value);
}

/** Data e hora no formato brasileiro. */
export function dateTime(iso: string): string {
  return dateFormat.format(new Date(iso));
}

/** Doze primeiros caracteres de um hash. */
export function shortHash(hash: string | null | undefined): string {
  return hash ? hash.slice(0, 12) : "—";
}

/** Frase sobre a concordância entre as redes. */
export function agreementText(agreement: number, total: number): string {
  if (agreement === total) return `${agreement} de ${total} modelos concordam`;
  if (agreement === 1) return "Modelos discordam — revisar";
  return `${agreement} de ${total} modelos concordam — revisar`;
}

/** Nome legível de uma entrada do stacking. */
export function featureLabel(feature: string): string {
  const index = feature.lastIndexOf("_");
  const model = feature.slice(0, index);
  return `P(${feature.slice(index + 1)}) do ${MODEL_LABEL[model] ?? model}`;
}

/** Contribuição de uma entrada para a pontuação de uma classe. */
export interface ContributionRow {
  feature: string;
  label: string;
  input: number;
  value: number;
}

/** Contribuições para uma classe, da maior para a menor em módulo. */
export function contributionRows(result: AnalysisResult, target: ClassName): ContributionRow[] {
  const contributions = result.contributions;
  if (!contributions) return [];
  return contributions.features
    .map((feature, i) => ({
      feature,
      label: featureLabel(feature),
      input: contributions.inputs[i],
      value: contributions.by_class[target].values[i],
    }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
}

/** Frase que cita a entrada de maior contribuição. */
export function contributionSentence(result: AnalysisResult, target: ClassName): string {
  const rows = contributionRows(result, target);
  if (rows.length === 0) return "Explicação do ensemble indisponível para esta análise.";
  const top = rows[0];
  const direction = top.value >= 0 ? "aumentou" : "reduziu";
  const [probability, model] = top.label.split(" do ");
  return `A probabilidade de ${probability.slice(2, -1)} atribuída pelo ${model} foi a entrada que mais ${direction} a pontuação de ${target}.`;
}
