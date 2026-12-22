import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import { Layout, PageHeader } from "./components/Layout";
import { AuditPage } from "./pages/AuditPage";
import { CasePage } from "./pages/CasePage";
import { ModelPage } from "./pages/ModelPage";
import { NewCasePage } from "./pages/NewCasePage";
import { QueuePage } from "./pages/QueuePage";
import { ReportPage } from "./pages/ReportPage";

/** Tela para endereços sem rota. */
function NotFound() {
  return (
    <>
      <PageHeader title="Página não encontrada" />
      <p>O endereço informado não existe.</p>
    </>
  );
}

/** Rotas da interface, todas dentro do mesmo layout. */
export function AppRoutes() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<QueuePage />} />
        <Route path="novo" element={<NewCasePage />} />
        <Route path="casos/:id" element={<CasePage />} />
        <Route path="casos/:id/relatorio" element={<ReportPage />} />
        <Route path="modelo" element={<ModelPage />} />
        <Route path="auditoria" element={<AuditPage />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}

/** Raiz da interface: cache das consultas à API e roteador. */
export function App() {
  const [client] = useState(
    () => new QueryClient({ defaultOptions: { queries: { retry: 1, staleTime: 5000 } } }),
  );
  return (
    <QueryClientProvider client={client}>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </QueryClientProvider>
  );
}
