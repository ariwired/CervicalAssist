import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { ErrorNote, PageHeader, Skeleton } from "../components/Layout";
import { EVENT_LABEL, dateTime } from "../lib/format";

const PAGE_SIZE = 25;

/** Trilha de auditoria, com filtro por evento e paginação. */
export function AuditPage() {
  const [eventType, setEventType] = useState("");
  const [page, setPage] = useState(0);
  const events = useQuery({
    queryKey: ["audit", eventType, page],
    queryFn: () =>
      api.audit({ offset: page * PAGE_SIZE, limit: PAGE_SIZE, event_type: eventType || undefined }),
    placeholderData: keepPreviousData,
  });
  const total = events.data?.total ?? 0;
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <>
      <PageHeader title="Auditoria" />
      <p className="mb-3 text-sm text-muted">
        Registro somente de inclusão: eventos não podem ser alterados nem excluídos.
      </p>
      <label className="mb-4 block text-sm">
        Tipo de evento
        <select
          className="field mt-1 block"
          value={eventType}
          onChange={(e) => {
            setEventType(e.target.value);
            setPage(0);
          }}
        >
          <option value="">Todos</option>
          {Object.entries(EVENT_LABEL).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </label>
      {events.isPending && <Skeleton lines={5} />}
      {events.isError && <ErrorNote error={events.error} />}
      {events.data && events.data.items.length === 0 && (
        <p className="card p-6 text-center">Nenhum evento registrado.</p>
      )}
      {events.data && events.data.items.length > 0 && (
        <>
          <div className="card overflow-x-auto">
            <table className="w-full text-sm">
              <caption className="sr-only">Eventos de auditoria, do mais recente ao mais antigo</caption>
              <thead className="border-b border-line text-left text-xs text-muted">
                <tr>
                  <th scope="col" className="px-3 py-2 font-medium">
                    Momento
                  </th>
                  <th scope="col" className="px-3 py-2 font-medium">
                    Evento
                  </th>
                  <th scope="col" className="px-3 py-2 font-medium">
                    Registro
                  </th>
                  <th scope="col" className="px-3 py-2 font-medium">
                    Resumo
                  </th>
                </tr>
              </thead>
              <tbody>
                {events.data.items.map((e) => (
                  <tr key={e.id} className="border-b border-line/60 last:border-0">
                    <td className="whitespace-nowrap px-3 py-2">{dateTime(e.created_at)}</td>
                    <td className="px-3 py-2">{EVENT_LABEL[e.event_type] ?? e.event_type}</td>
                    <td className="px-3 py-2 font-mono">
                      {e.entity_type === "caso" ? (
                        <Link className="text-accent underline" to={`/casos/${e.entity_id}`}>
                          {e.entity_id}
                        </Link>
                      ) : (
                        e.entity_id
                      )}
                    </td>
                    <td className="px-3 py-2">{e.summary}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <nav aria-label="Paginação" className="mt-3 flex items-center gap-3 text-sm">
            <button type="button" className="btn" disabled={page === 0} onClick={() => setPage((p) => p - 1)}>
              Anterior
            </button>
            <span aria-live="polite">
              Página {page + 1} de {pages} · {total} evento(s)
            </span>
            <button
              type="button"
              className="btn"
              disabled={page + 1 >= pages}
              onClick={() => setPage((p) => p + 1)}
            >
              Próxima
            </button>
          </nav>
        </>
      )}
    </>
  );
}
