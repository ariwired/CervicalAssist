import { useQuery } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { PriorityBadge } from "../components/Badges";
import { ErrorNote, PageHeader, Skeleton } from "../components/Layout";
import { PRIORITY_LABEL, REVIEW_STATUS_LABEL, dateTime, percent } from "../lib/format";

/** Fila de trabalho, com filtros, na ordem definida pela API. */
export function QueuePage() {
  const [priority, setPriority] = useState("");
  const [reviewStatus, setReviewStatus] = useState("");
  const [search, setSearch] = useState("");
  const filters = { priority, review_status: reviewStatus, search: search.trim() };
  const cases = useQuery({
    queryKey: ["cases", filters],
    queryFn: () => api.cases(filters),
    refetchInterval: (query) => (query.state.data?.items.some((c) => c.processing) ? 2000 : false),
  });
  const filtered = Boolean(priority || reviewStatus || search.trim());

  return (
    <>
      <PageHeader title="Fila de trabalho">
        <Link to="/novo" className="btn btn-primary">
          <Plus aria-hidden="true" size={16} />
          Novo caso
        </Link>
      </PageHeader>
      <form
        className="mb-4 flex flex-wrap items-end gap-3"
        onSubmit={(e) => e.preventDefault()}
        role="search"
      >
        <label className="text-sm">
          Prioridade
          <select className="field mt-1 block" value={priority} onChange={(e) => setPriority(e.target.value)}>
            <option value="">Todas</option>
            {Object.entries(PRIORITY_LABEL).map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          Estado da revisão
          <select
            className="field mt-1 block"
            value={reviewStatus}
            onChange={(e) => setReviewStatus(e.target.value)}
          >
            <option value="">Todos</option>
            {Object.entries(REVIEW_STATUS_LABEL).map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          Buscar por identificador
          <input
            className="field mt-1 block"
            type="search"
            value={search}
            maxLength={32}
            onChange={(e) => setSearch(e.target.value)}
          />
        </label>
      </form>

      {cases.isPending && <Skeleton lines={5} />}
      {cases.isError && <ErrorNote error={cases.error} />}
      {cases.data && cases.data.items.length === 0 && (
        <div className="card p-8 text-center">
          {filtered ? (
            <p>Nenhum caso corresponde aos filtros.</p>
          ) : (
            <>
              <p className="text-lg font-medium">Nenhum caso na fila.</p>
              <p className="mx-auto mt-1 max-w-xl text-sm text-muted">
                Crie um caso enviando as imagens das células. O sistema ordena a fila pela prioridade de
                revisão e registra a sua decisão em cada célula.
              </p>
              <Link to="/novo" className="btn btn-primary mt-4">
                Criar o primeiro caso
              </Link>
            </>
          )}
        </div>
      )}
      {cases.data && cases.data.items.length > 0 && (
        <div className="card overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="sr-only">Casos ordenados por prioridade e por risco</caption>
            <thead className="border-b border-line text-left text-xs text-muted">
              <tr>
                <th scope="col" className="px-3 py-2 font-medium">
                  Caso
                </th>
                <th scope="col" className="px-3 py-2 font-medium">
                  Prioridade
                </th>
                <th scope="col" className="px-3 py-2 font-medium">
                  Criado em
                </th>
                <th scope="col" className="px-3 py-2 text-right font-medium">
                  Células
                </th>
                <th scope="col" className="px-3 py-2 text-right font-medium">
                  Prioritárias
                </th>
                <th scope="col" className="px-3 py-2 text-right font-medium">
                  Risco do caso
                </th>
                <th scope="col" className="px-3 py-2 font-medium">
                  Revisão
                </th>
              </tr>
            </thead>
            <tbody>
              {cases.data.items.map((item) => (
                <tr key={item.id} className="border-b border-line/60 last:border-0 hover:bg-surface">
                  <th scope="row" className="px-3 py-2 text-left font-medium">
                    <Link to={`/casos/${item.id}`} className="font-mono text-accent underline">
                      {item.id}
                    </Link>
                  </th>
                  <td className="px-3 py-2">
                    {item.processing ? (
                      <span className="text-muted">
                        Processando {item.n_processed + item.n_failed} de {item.n_cells}…
                      </span>
                    ) : (
                      <PriorityBadge priority={item.priority} />
                    )}
                  </td>
                  <td className="px-3 py-2">{dateTime(item.created_at)}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{item.n_cells}</td>
                  <td className="px-3 py-2 text-right tabular-nums">{item.n_priority}</td>
                  <td
                    className="px-3 py-2 text-right tabular-nums"
                    title="Maior P(HSIL) entre as células do caso"
                  >
                    {percent(item.risk)}
                  </td>
                  <td className="px-3 py-2">
                    {REVIEW_STATUS_LABEL[item.review_status]}{" "}
                    <span className="text-muted">
                      ({item.n_reviewed}/{item.n_processed})
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
