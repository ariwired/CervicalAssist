/** Cliente HTTP da API. As telas não chamam fetch diretamente. */

import type {
  Analysis,
  AuditList,
  CaseCreated,
  CaseDetail,
  CaseSummary,
  ClassName,
  Health,
  ModelsInfo,
  Report,
  Review,
} from "./types";

/** Endereço da API; em desenvolvimento e em produção, o prefixo /api é repassado ao serviço. */
export const API_BASE: string = import.meta.env.VITE_API_URL ?? "/api";

/** Erro da API com status HTTP, código e mensagem. O status 0 indica falta de conexão. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

/** Faz a requisição e converte respostas de erro em ApiError. */
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiError(0, "sem_conexao", "Não foi possível conectar ao serviço de análise.");
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const error = body?.error;
    throw new ApiError(
      response.status,
      error?.code ?? `http_${response.status}`,
      error?.message ?? body?.reason ?? "A requisição não foi atendida.",
    );
  }
  return body as T;
}

/** Endereço de uma imagem ou de um mapa servido pela API. */
export function assetUrl(path: string, params?: Record<string, string | number>): string {
  const query = params
    ? `?${new URLSearchParams(Object.entries(params).map(([k, v]) => [k, String(v)]))}`
    : "";
  return `${API_BASE}${path}${query}`;
}

/** Uma função por rota da API. */
export const api = {
  health: () => request<Health>("/health"),
  models: () => request<ModelsInfo>("/models"),
  cases: (filters: { priority?: string; review_status?: string; search?: string }) => {
    const params = new URLSearchParams(
      Object.entries(filters).filter((entry): entry is [string, string] => Boolean(entry[1])),
    );
    const query = params.toString();
    return request<{ items: CaseSummary[]; total: number }>(`/cases${query ? `?${query}` : ""}`);
  },
  getCase: (id: string) => request<CaseDetail>(`/cases/${id}`),
  createCase: (files: File[], profile: string) => {
    const form = new FormData();
    files.forEach((file) => form.append("files", file, file.name));
    form.append("profile", profile);
    return request<CaseCreated>("/cases", { method: "POST", body: form });
  },
  getAnalysis: (id: string) => request<Analysis>(`/analyses/${id}`),
  review: (analysisId: string, body: { agrees: boolean; final_class?: ClassName; justification?: string }) =>
    request<Review>(`/analyses/${analysisId}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  report: (caseId: string) => request<Report>(`/cases/${caseId}/report`),
  audit: (params: { offset: number; limit: number; event_type?: string }) => {
    const query = new URLSearchParams({ offset: String(params.offset), limit: String(params.limit) });
    if (params.event_type) query.set("event_type", params.event_type);
    return request<AuditList>(`/audit?${query}`);
  },
};
