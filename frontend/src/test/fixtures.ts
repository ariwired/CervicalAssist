import type { Analysis, CaseDetail, Health, ModelsInfo } from "../api/types";

/** Análise concluída, com campos substituíveis. */
export function makeAnalysis(overrides: Partial<Analysis> = {}): Analysis {
  return {
    id: "an1",
    case_id: "caso1",
    position: 0,
    created_at: "2026-11-16T12:00:00Z",
    status: "concluida",
    error: null,
    image: { sha256: "a".repeat(64), width: 120, height: 100, format: "PNG" },
    profile: "external",
    predicted_class: "HSIL",
    confidence: 0.7,
    hsil_probability: 0.7,
    priority: "prioritaria",
    triage_rule: "hsil_threshold",
    result: {
      class_order: ["HSIL", "LSIL", "NILM"],
      ensemble: {
        predicted_class: "HSIL",
        confidence: 0.7,
        probabilities: { HSIL: 0.7, LSIL: 0.2, NILM: 0.1 },
      },
      base_models: {
        resnet50: {
          display_name: "ResNet50",
          predicted_class: "HSIL",
          confidence: 0.8,
          probabilities: { HSIL: 0.8, LSIL: 0.1, NILM: 0.1 },
        },
        efficientnet_b0: {
          display_name: "EfficientNet-B0",
          predicted_class: "HSIL",
          confidence: 0.6,
          probabilities: { HSIL: 0.6, LSIL: 0.3, NILM: 0.1 },
        },
        vit_b16: {
          display_name: "ViT-B/16",
          predicted_class: "LSIL",
          confidence: 0.5,
          probabilities: { HSIL: 0.4, LSIL: 0.5, NILM: 0.1 },
        },
      },
      contributions: {
        features: [
          "resnet50_HSIL",
          "resnet50_LSIL",
          "resnet50_NILM",
          "efficientnet_HSIL",
          "efficientnet_LSIL",
          "efficientnet_NILM",
          "vit_HSIL",
          "vit_LSIL",
          "vit_NILM",
        ],
        inputs: [0.8, 0.1, 0.1, 0.6, 0.3, 0.1, 0.4, 0.5, 0.1],
        by_class: {
          HSIL: {
            intercept: -0.2,
            values: [0.5, -0.1, -0.05, 0.3, -0.1, -0.02, 0.9, -0.2, -0.03],
            logit: 1.1,
          },
          LSIL: { intercept: 0.1, values: [-0.2, 0.1, 0, -0.1, 0.2, 0, -0.3, 0.4, 0], logit: 0.2 },
          NILM: { intercept: 0.1, values: [-0.3, 0, 0.05, -0.2, -0.1, 0.02, -0.6, -0.2, 0.03], logit: -1.2 },
        },
      },
      uncertainty: { entropy: 0.6, agreement: 2, n_models: 3, margin: 0.5 },
      triage: {
        priority: "prioritaria",
        rule: "hsil_threshold",
        reason: "P(HSIL) acima do limiar de triagem",
        hsil_threshold: 0.4,
        entropy_threshold: 0.56,
      },
      maps: {
        resnet50: { available: true, error: null, method: "GradCAMManual", target_class: "HSIL" },
        efficientnet_b0: { available: true, error: null, method: "GradCAMManual", target_class: "HSIL" },
        vit_b16: {
          available: false,
          error: "Mapa indisponível para este modelo.",
          method: null,
          target_class: null,
        },
      },
      timings_ms: { total: 321, models: { resnet50: 30 }, gradcam: { resnet50: 40 } },
      device: "cpu",
      device_name: "CPU",
      clahe_clip_limit: 2,
    },
    model_version: "ic-baseline-v1",
    artifact_hashes: { resnet50: "b".repeat(64) },
    code_version: "c".repeat(40),
    policy_version: "1",
    policy_sha256: "d".repeat(64),
    reviews: [],
    images: { original: "/analyses/an1/images/original", model_input: "/analyses/an1/images/model_input" },
    maps: { resnet50: "/analyses/an1/maps/resnet50", efficientnet_b0: "/analyses/an1/maps/efficientnet_b0" },
    ...overrides,
  };
}

/** Caso com as análises dadas. */
export function makeCase(analyses: Analysis[] = [makeAnalysis()]): CaseDetail {
  return {
    id: "caso1",
    created_at: "2026-11-16T12:00:00Z",
    profile: "external",
    priority: "prioritaria",
    risk: 0.7,
    n_cells: analyses.length,
    n_processed: analyses.length,
    n_failed: 0,
    n_priority: 1,
    n_inconclusive: 0,
    n_reviewed: analyses.filter((a) => a.reviews.length > 0).length,
    review_status: "pendente",
    processing: false,
    analyses,
  };
}

/** Serviço em funcionamento. */
export const HEALTH_OK: Health = {
  status: "ok",
  reason: null,
  device: "cpu",
  device_name: "CPU",
  model_version: "ic-baseline-v1",
  code_version: "teste",
  artifacts: [],
};

/** Descrição de um modelo sintético. */
export const MODELS: ModelsInfo = {
  model_version: "ic-baseline-v1",
  description: null,
  class_order: ["HSIL", "LSIL", "NILM"],
  canonical_generation: null,
  base_models: [{ key: "resnet50", display_name: "ResNet50", architecture: null, explanation_method: null }],
  meta_model: { type: "LogisticRegression" },
  profiles: [
    { name: "external", label: "Externo", clahe_clip_limit: 2, research_only: false },
    { name: "herlev", label: "Herlev", clahe_clip_limit: 1, research_only: true },
  ],
  default_profile: "external",
  triage_policy: { version: "1", sha256: "e".repeat(64), hsil_threshold: 0.4, entropy_threshold: 0.56 },
  artifact_hashes: {},
  reference_metrics: [
    {
      dataset: "test:herlev",
      classifier: "stacking",
      metric: "sensitivity_HSIL",
      value: 0.7347,
      ci_low: 0.6442,
      ci_high: 0.8217,
      n_cells: 274,
    },
  ],
  external_evaluation_available: false,
};

/** Troca fetch por respostas fixas e devolve as chamadas feitas. */
export function mockFetch(routes: Record<string, (init?: RequestInit) => unknown>) {
  const calls: { url: string; init?: RequestInit }[] = [];
  const handler = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input).replace(/^\/api/, "");
    calls.push({ url, init });
    const key = Object.keys(routes)
      .sort((a, b) => b.length - a.length)
      .find((k) => {
        const [method, path] = k.includes(" ") ? k.split(" ") : ["GET", k];
        return (init?.method ?? "GET") === method && url.split("?")[0] === path;
      });
    if (!key) {
      return new Response(
        JSON.stringify({ error: { code: "nao_encontrado", message: "Registro não encontrado." } }),
        {
          status: 404,
        },
      );
    }
    const body = routes[key](init);
    if (body instanceof Response) return body;
    return new Response(JSON.stringify(body), { status: 200 });
  };
  globalThis.fetch = handler as typeof fetch;
  return calls;
}
