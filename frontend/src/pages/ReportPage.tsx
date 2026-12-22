import { useQuery } from "@tanstack/react-query";
import { Printer } from "lucide-react";
import { Link, useParams } from "react-router-dom";
import { api, assetUrl } from "../api/client";
import type { Analysis } from "../api/types";
import { ErrorNote, PageHeader, Skeleton } from "../components/Layout";
import { MODEL_LABEL, PRIORITY_LABEL, dateTime, percent, shortHash } from "../lib/format";

/** Rede com maior contribuição para a classe sugerida, entre as que têm mapa. */
export function strongestModel(analysis: Analysis): string | null {
  const contributions = analysis.result?.contributions;
  const predicted = analysis.predicted_class;
  if (!contributions || !predicted) return Object.keys(analysis.maps)[0] ?? null;
  const totals = new Map<string, number>();
  contributions.features.forEach((feature, i) => {
    const model = feature.slice(0, feature.lastIndexOf("_"));
    totals.set(model, (totals.get(model) ?? 0) + Math.abs(contributions.by_class[predicted].values[i]));
  });
  const ranked = [...totals.entries()].sort((a, b) => b[1] - a[1]).map(([model]) => model);
  for (const prefix of ranked) {
    const key = Object.keys(analysis.maps).find((k) => k.startsWith(prefix));
    if (key) return key;
  }
  return Object.keys(analysis.maps)[0] ?? null;
}

/** Relatório do caso para impressão. */
export function ReportPage() {
  const { id = "" } = useParams();
  const report = useQuery({
    queryKey: ["report", id],
    queryFn: () => api.report(id),
    staleTime: Infinity,
    refetchOnWindowFocus: false,
  });
  if (report.isPending) return <Skeleton lines={6} />;
  if (report.isError) return <ErrorNote error={report.error} />;
  const { case: data, warnings, model_version, code_version, generated_at } = report.data;

  return (
    <>
      <PageHeader title={`Relatório do caso ${data.id}`}>
        <div className="no-print flex gap-2">
          <Link to={`/casos/${data.id}`} className="btn">
            Voltar ao caso
          </Link>
          <button type="button" className="btn btn-primary" onClick={() => window.print()}>
            <Printer aria-hidden="true" size={16} />
            Imprimir ou salvar em PDF
          </button>
        </div>
      </PageHeader>
      <section className="card mb-4 p-4" aria-label="Avisos de uso">
        <ul className="list-disc space-y-0.5 pl-5 text-sm font-medium">
          {warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      </section>
      <dl className="mb-4 grid grid-cols-2 gap-x-6 gap-y-1 text-sm md:grid-cols-4">
        <div>
          <dt className="text-muted">Caso</dt>
          <dd className="font-mono">{data.id}</dd>
        </div>
        <div>
          <dt className="text-muted">Criado em</dt>
          <dd>{dateTime(data.created_at)}</dd>
        </div>
        <div>
          <dt className="text-muted">Relatório gerado em</dt>
          <dd>{dateTime(generated_at)}</dd>
        </div>
        <div>
          <dt className="text-muted">Versão do modelo</dt>
          <dd>
            {model_version} <span className="font-mono">({shortHash(code_version)})</span>
          </dd>
        </div>
      </dl>
      <div className="card overflow-x-auto">
        <table className="w-full text-sm">
          <caption className="sr-only">
            Células do caso, sugestão do sistema e decisão do profissional
          </caption>
          <thead className="border-b border-line text-left text-xs text-muted">
            <tr>
              <th scope="col" className="px-3 py-2 font-medium">
                Célula
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                Imagem e mapa
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                Sugestão do sistema
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                Prioridade
              </th>
              <th scope="col" className="px-3 py-2 font-medium">
                Decisão do profissional
              </th>
            </tr>
          </thead>
          <tbody>
            {data.analyses.map((a) => {
              const review = a.reviews[a.reviews.length - 1];
              const model = strongestModel(a);
              return (
                <tr key={a.id} className="border-b border-line/60 align-top last:border-0">
                  <th scope="row" className="px-3 py-2 text-left font-medium">
                    {a.position + 1}
                  </th>
                  <td className="px-3 py-2">
                    <div className="flex gap-2">
                      {a.images.original && (
                        <img
                          src={assetUrl(a.images.original)}
                          alt={`Célula ${a.position + 1}`}
                          className="h-20 w-20 rounded object-cover"
                        />
                      )}
                      {model && a.maps[model] && (
                        <figure>
                          <img
                            src={assetUrl(a.maps[model], { opacity: 0.5 })}
                            alt={`Mapa do modelo ${MODEL_LABEL[model] ?? model}`}
                            className="h-20 w-20 rounded object-cover"
                          />
                          <figcaption className="text-[0.65rem] text-muted">
                            {MODEL_LABEL[model] ?? model}
                          </figcaption>
                        </figure>
                      )}
                    </div>
                  </td>
                  <td className="px-3 py-2">
                    {a.predicted_class ? (
                      <>
                        {a.predicted_class} <span className="text-muted">({percent(a.confidence)})</span>
                      </>
                    ) : (
                      <span className="text-muted">{a.error ?? "Sem resultado"}</span>
                    )}
                  </td>
                  <td className="px-3 py-2">{a.priority ? PRIORITY_LABEL[a.priority] : "—"}</td>
                  <td className="px-3 py-2">
                    {review ? (
                      <>
                        {review.agrees ? "Concorda" : "Discorda"} — classe final{" "}
                        <strong>{review.final_class}</strong>
                        <br />
                        <span className="text-muted">{dateTime(review.created_at)}</span>
                        {review.justification && <p className="mt-0.5">{review.justification}</p>}
                      </>
                    ) : (
                      <span className="text-muted">Não revisada</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-muted">
        Os mapas indicam regiões que influenciaram o modelo e não demonstram critério morfológico. As
        sugestões são de nível celular e não constituem resultado de lâmina.
      </p>
    </>
  );
}
