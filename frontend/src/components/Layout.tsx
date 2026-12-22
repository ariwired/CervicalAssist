import { useQuery } from "@tanstack/react-query";
import { AlertOctagon, Moon, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { ApiError, api } from "../api/client";

const NAV = [
  { to: "/", label: "Fila de trabalho", end: true },
  { to: "/novo", label: "Novo caso", end: false },
  { to: "/modelo", label: "Sobre o modelo", end: false },
  { to: "/auditoria", label: "Auditoria", end: false },
];

/** Tema claro ou escuro, guardado no navegador. */
function useTheme(): [string, () => void] {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("tema") ?? "light";
    } catch {
      return "light";
    }
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("tema", theme);
    } catch {
      return;
    }
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "dark" ? "light" : "dark"))];
}

/** Estado do serviço, consultado a cada 30 segundos. */
export function useHealth() {
  return useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 30_000, retry: false });
}

/** Aviso exibido quando o serviço não pode analisar imagens. */
export function ServiceBanner() {
  const health = useHealth();
  if (health.isPending || health.data?.status === "ok") return null;
  const reason =
    health.error instanceof ApiError
      ? health.error.message
      : (health.data?.reason ?? "O serviço de análise está indisponível.");
  return (
    <div
      role="alert"
      className="no-print flex items-start gap-2 border-b border-priority bg-priority-bg px-4 py-3 text-sm text-priority"
    >
      <AlertOctagon aria-hidden="true" size={18} className="mt-0.5 shrink-0" />
      <p>
        <strong>Análises indisponíveis.</strong> {reason} Novas imagens não podem ser enviadas até a correção.
      </p>
    </div>
  );
}

/** Aviso permanente de protótipo de pesquisa. */
export function ResearchNotice() {
  return (
    <div
      role="note"
      aria-label="Aviso de uso"
      className="border-b border-inconclusive bg-inconclusive-bg px-4 py-2 text-sm text-inconclusive"
    >
      <p className="mx-auto max-w-[1400px]">
        <strong>Protótipo de pesquisa, não destinado a uso clínico.</strong> Na avaliação externa, os modelos
        não generalizaram para a citologia convencional da base CRIC.
      </p>
    </div>
  );
}

/** Cabeçalho, avisos, navegação e rodapé comuns a todas as telas. */
export function Layout() {
  const [theme, toggleTheme] = useTheme();
  return (
    <div className="min-h-screen">
      <a
        href="#conteudo"
        className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-panel focus:px-3 focus:py-2"
      >
        Ir para o conteúdo
      </a>
      <header className="no-print border-b border-line bg-panel">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3">
          <div>
            <p className="text-lg font-semibold leading-tight">CervicalAssist</p>
            <p className="text-xs text-muted">Apoio à triagem citológica · protótipo de pesquisa</p>
          </div>
          <nav aria-label="Principal" className="flex flex-1 flex-wrap gap-1">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) =>
                  `rounded-md px-3 py-2 text-sm font-medium ${
                    isActive ? "bg-accent text-accent-ink" : "text-ink hover:bg-surface"
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>
          <button type="button" className="btn" onClick={toggleTheme} aria-pressed={theme === "dark"}>
            {theme === "dark" ? <Sun aria-hidden="true" size={16} /> : <Moon aria-hidden="true" size={16} />}
            Modo escuro
          </button>
        </div>
      </header>
      <ResearchNotice />
      <ServiceBanner />
      <main id="conteudo" className="mx-auto max-w-[1400px] px-4 py-6">
        <Outlet />
      </main>
      <footer className="no-print mx-auto max-w-[1400px] px-4 pb-6 text-xs text-muted">
        A saída do sistema é uma sugestão para apoiar a triagem. Não é laudo e não substitui a avaliação do
        profissional. Sem validação clínica.
      </footer>
    </div>
  );
}

/** Título da tela, com espaço para ações. */
export function PageHeader({ title, children }: { title: string; children?: React.ReactNode }) {
  return (
    <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
      <h1 className="text-2xl font-semibold">{title}</h1>
      {children}
    </div>
  );
}

/** Marcador exibido durante o carregamento. */
export function Skeleton({ lines = 3 }: { lines?: number }) {
  return (
    <div role="status" aria-label="Carregando" className="space-y-2">
      {Array.from({ length: lines }, (_, i) => (
        <div key={i} className="h-9 animate-pulse rounded bg-line/50" />
      ))}
    </div>
  );
}

/** Mensagem de erro de uma consulta. */
export function ErrorNote({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : "Não foi possível carregar os dados.";
  return (
    <p role="alert" className="card border-priority bg-priority-bg p-3 text-sm text-priority">
      {message}
    </p>
  );
}
