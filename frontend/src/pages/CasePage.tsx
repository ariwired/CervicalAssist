import * as Collapsible from "@radix-ui/react-collapsible";
import { useQuery } from "@tanstack/react-query";
import { ChevronDown, FileText } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { api, assetUrl } from "../api/client";
import type { Analysis } from "../api/types";
import { AgreementBadge, ClassBadge, PriorityBadge, ReviewedMark } from "../components/Badges";
import { BaseModelLine, ContributionChart, ProbabilityBars } from "../components/Charts";
import { ErrorNote, PageHeader, Skeleton } from "../components/Layout";
import { MapViewer } from "../components/MapViewer";
import { ReviewPanel, type ReviewPanelHandle } from "../components/ReviewPanel";
import { CLASS_LABEL, MODEL_LABEL, dateTime, decimal, percent, shortHash } from "../lib/format";

/** Indica se o foco está num campo de texto, onde os atalhos ficam desligados. */
function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable;
}

/** Miniatura de uma célula com sugestão, prioridade e revisão. */
function Thumbnail({
  analysis,
  selected,
  onSelect,
}: {
  analysis: Analysis;
  selected: boolean;
  onSelect: () => void;
}) {
  const label =
    analysis.status === "concluida"
      ? `Célula ${analysis.position + 1}, sugestão ${analysis.predicted_class}`
      : `Célula ${analysis.position + 1}, ${analysis.status === "pendente" ? "em processamento" : "falhou"}`;
  return (
    <li>
      <button
        type="button"
        aria-pressed={selected}
        aria-label={label}
        onClick={onSelect}
        className={`card w-full p-1 text-left ${selected ? "ring-2 ring-accent" : ""}`}
      >
        {analysis.images.original ? (
          <img
            src={assetUrl(analysis.images.original)}
            alt=""
            className="aspect-square w-full rounded object-cover"
          />
        ) : (
          <div className="flex aspect-square items-center justify-center rounded bg-surface text-xs text-muted">
            {analysis.status === "pendente" ? "Processando…" : "Falhou"}
          </div>
        )}
        <div className="mt-1 flex flex-wrap items-center gap-1">
          {analysis.predicted_class && <ClassBadge name={analysis.predicted_class} />}
          {analysis.priority && <PriorityBadge priority={analysis.priority} compact />}
          <ReviewedMark reviewed={analysis.reviews.length > 0} />
        </div>
      </button>
    </li>
  );
}

/** Versões, hashes e tempos de uma análise. */
function TechnicalDetails({ analysis }: { analysis: Analysis }) {
  const result = analysis.result;
  if (!result) return null;
  const timings = result.timings_ms;
  return (
    <Collapsible.Root className="card">
      <Collapsible.Trigger className="flex w-full items-center justify-between p-4 text-left text-base font-semibold">
        Detalhes técnicos
        <ChevronDown aria-hidden="true" size={18} />
      </Collapsible.Trigger>
      <Collapsible.Content className="border-t border-line p-4">
        <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
          <dt className="text-muted">Versão do modelo</dt>
          <dd>{analysis.model_version}</dd>
          <dt className="text-muted">Versão do código</dt>
          <dd className="font-mono">{shortHash(analysis.code_version)}</dd>
          <dt className="text-muted">Política de triagem</dt>
          <dd>
            versão {analysis.policy_version}{" "}
            <span className="font-mono">({shortHash(analysis.policy_sha256)})</span>
          </dd>
          <dt className="text-muted">Perfil</dt>
          <dd>
            {analysis.profile} (limite de contraste {decimal(result.clahe_clip_limit)})
          </dd>
          <dt className="text-muted">Dispositivo</dt>
          <dd>{result.device_name}</dd>
          <dt className="text-muted">Imagem</dt>
          <dd>
            {analysis.image.width}×{analysis.image.height} px, {analysis.image.format},{" "}
            <span className="font-mono">{shortHash(analysis.image.sha256)}</span>
          </dd>
          <dt className="text-muted">Incerteza</dt>
          <dd>
            entropia normalizada {decimal(result.uncertainty.entropy)}, margem{" "}
            {decimal(result.uncertainty.margin)}
          </dd>
          {Object.entries(analysis.artifact_hashes ?? {}).map(([name, hash]) => (
            <div key={name} className="contents">
              <dt className="text-muted">Hash — {MODEL_LABEL[name] ?? name}</dt>
              <dd className="font-mono">{shortHash(hash)}</dd>
            </div>
          ))}
          <dt className="text-muted">Tempo total</dt>
          <dd>{Math.round(timings.total)} ms</dd>
          {Object.entries(timings.models ?? {}).map(([name, ms]) => (
            <div key={name} className="contents">
              <dt className="text-muted">Inferência — {MODEL_LABEL[name] ?? name}</dt>
              <dd>
                {Math.round(ms)} ms (mapa: {Math.round(timings.gradcam?.[name] ?? 0)} ms)
              </dd>
            </div>
          ))}
        </dl>
      </Collapsible.Content>
    </Collapsible.Root>
  );
}

/** Sugestão, mapas, contribuições e revisão da célula selecionada. */
function AnalysisDetail({
  analysis,
  reviewRef,
}: {
  analysis: Analysis;
  reviewRef: React.Ref<ReviewPanelHandle>;
}) {
  if (analysis.status === "pendente") {
    return (
      <div className="card p-6">
        <p className="mb-3 text-sm">Processando esta célula…</p>
        <Skeleton lines={4} />
      </div>
    );
  }
  const result = analysis.result;
  if (analysis.status === "falhou" || !result || !analysis.predicted_class || !analysis.priority) {
    return (
      <p role="alert" className="card border-priority bg-priority-bg p-4 text-sm text-priority">
        Não foi possível analisar esta imagem. {analysis.error}
      </p>
    );
  }
  return (
    <div className="space-y-4">
      <section className="card p-4" aria-labelledby="titulo-sugestao">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <p className="text-xs uppercase tracking-wide text-muted">Sugestão do sistema</p>
            <h2 id="titulo-sugestao" className="text-xl font-semibold">
              {CLASS_LABEL[analysis.predicted_class]}
            </h2>
            <p className="text-sm text-muted">
              Probabilidade atribuída pelo ensemble:{" "}
              <strong className="text-ink">{percent(analysis.confidence)}</strong>
            </p>
          </div>
          <div className="flex flex-col items-end gap-1">
            <PriorityBadge priority={analysis.priority} />
            <AgreementBadge agreement={result.uncertainty.agreement} total={result.uncertainty.n_models} />
          </div>
        </div>
        <p className="mt-2 text-sm">
          <span className="text-muted">Motivo da prioridade:</span> {result.triage.reason}.
        </p>
        <div className="mt-3 grid gap-3 md:grid-cols-2">
          <div>
            <h3 className="mb-1 text-sm font-medium">Probabilidades do ensemble</h3>
            <ProbabilityBars
              probabilities={result.ensemble.probabilities}
              order={result.class_order}
              predicted={result.ensemble.predicted_class}
            />
          </div>
          <div>
            <h3 className="mb-1 text-sm font-medium">Classe sugerida por modelo</h3>
            <BaseModelLine result={result} />
          </div>
        </div>
      </section>

      <ReviewPanel ref={reviewRef} analysis={analysis} key={analysis.id} />

      <section className="card p-4" aria-labelledby="titulo-mapas">
        <h3 id="titulo-mapas" className="mb-2 text-base font-semibold">
          Imagem e mapas
        </h3>
        <MapViewer analysis={analysis} key={analysis.id} />
      </section>

      <Collapsible.Root className="card">
        <Collapsible.Trigger className="flex w-full items-center justify-between p-4 text-left text-base font-semibold">
          Como o ensemble decidiu
          <ChevronDown aria-hidden="true" size={18} />
        </Collapsible.Trigger>
        <Collapsible.Content className="border-t border-line p-4">
          <ContributionChart result={result} key={analysis.id} />
        </Collapsible.Content>
      </Collapsible.Root>

      <TechnicalDetails analysis={analysis} />
    </div>
  );
}

/** Tela do caso: miniaturas, detalhe da célula e revisão. */
export function CasePage() {
  const { id = "" } = useParams();
  const location = useLocation();
  const rejected: { filename: string; reason: string }[] = location.state?.rejected ?? [];
  const reviewRef = useRef<ReviewPanelHandle>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const query = useQuery({
    queryKey: ["case", id],
    queryFn: () => api.getCase(id),
    refetchInterval: (q) => (q.state.data?.processing ? 1500 : false),
  });
  const analyses = useMemo(() => query.data?.analyses ?? [], [query.data]);
  const selected = analyses.find((a) => a.id === selectedId) ?? analyses[0];

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey || isTypingTarget(event.target)) return;
      const index = analyses.findIndex((a) => a.id === selected?.id);
      const key = event.key.toLowerCase();
      const panel = reviewRef.current;
      if (event.key === "ArrowRight" || event.key === "ArrowDown") {
        if (index < analyses.length - 1) setSelectedId(analyses[index + 1].id);
      } else if (event.key === "ArrowLeft" || event.key === "ArrowUp") {
        if (index > 0) setSelectedId(analyses[index - 1].id);
      } else if (key === "a") {
        panel?.agree();
      } else if (key === "d") {
        panel?.startDisagree();
      } else if (["1", "2", "3"].includes(key) && panel?.isChoosing()) {
        panel.choose(Number(key) - 1);
      } else {
        return;
      }
      event.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [analyses, selected?.id]);

  if (query.isPending) return <Skeleton lines={6} />;
  if (query.isError) return <ErrorNote error={query.error} />;
  const data = query.data;

  return (
    <>
      <PageHeader title={`Caso ${data.id}`}>
        <Link to={`/casos/${data.id}/relatorio`} className="btn">
          <FileText aria-hidden="true" size={16} />
          Relatório do caso
        </Link>
      </PageHeader>
      <p className="mb-3 text-sm text-muted">
        Criado em {dateTime(data.created_at)} · {data.n_cells} célula(s) · {data.n_priority} prioritária(s) ·{" "}
        {data.n_reviewed} de {data.n_processed} revisada(s)
        {data.processing ? ` · processando ${data.n_processed + data.n_failed} de ${data.n_cells}` : ""}
      </p>
      {data.processing && (
        <progress
          className="mb-3 w-full"
          max={data.n_cells}
          value={data.n_processed + data.n_failed}
          aria-label="Progresso do processamento do caso"
        />
      )}
      {rejected.length > 0 && (
        <div
          role="alert"
          className="card mb-3 border-inconclusive bg-inconclusive-bg p-3 text-sm text-inconclusive"
        >
          Arquivos não incluídos no caso:
          <ul className="list-disc pl-5">
            {rejected.map((r) => (
              <li key={r.filename}>
                {r.filename}: {r.reason}
              </li>
            ))}
          </ul>
        </div>
      )}
      <p className="no-print mb-3 text-xs text-muted">
        Atalhos: setas navegam entre as células · <kbd>A</kbd> concordo · <kbd>D</kbd> discordo · <kbd>1</kbd>{" "}
        NILM, <kbd>2</kbd> LSIL, <kbd>3</kbd> HSIL ao discordar.
      </p>
      <div className="grid gap-4 lg:grid-cols-[minmax(200px,280px)_1fr]">
        <nav aria-label="Células do caso">
          <ul className="grid grid-cols-3 gap-2 lg:grid-cols-2">
            {analyses.map((a) => (
              <Thumbnail
                key={a.id}
                analysis={a}
                selected={a.id === selected?.id}
                onSelect={() => setSelectedId(a.id)}
              />
            ))}
          </ul>
        </nav>
        <div className="min-w-0">
          {selected && <AnalysisDetail analysis={selected} reviewRef={reviewRef} />}
        </div>
      </div>
    </>
  );
}
