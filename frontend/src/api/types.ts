export type ClassName = "HSIL" | "LSIL" | "NILM";
export type Priority = "prioritaria" | "inconclusiva" | "rotina";
export type ReviewStatus = "pendente" | "em_revisao" | "concluida";

export interface Review {
  id: number;
  created_at: string;
  agrees: boolean;
  suggested_class: string;
  final_class: string;
  justification: string | null;
}

export interface ModelOutput {
  display_name: string;
  predicted_class: ClassName;
  confidence: number;
  probabilities: Record<ClassName, number>;
}

export interface ClassContribution {
  intercept: number;
  values: number[];
  logit: number;
}

export interface AnalysisResult {
  class_order: ClassName[];
  ensemble: { predicted_class: ClassName; confidence: number; probabilities: Record<ClassName, number> };
  base_models: Record<string, ModelOutput>;
  contributions: {
    features: string[];
    inputs: number[];
    by_class: Record<ClassName, ClassContribution>;
  } | null;
  uncertainty: { entropy: number; agreement: number; n_models: number; margin: number };
  triage: {
    priority: Priority;
    rule: string;
    reason: string;
    hsil_threshold: number;
    entropy_threshold: number;
  };
  maps: Record<
    string,
    { available: boolean; error: string | null; method: string | null; target_class: string | null }
  >;
  timings_ms: {
    total: number;
    preprocessing?: number;
    stacking?: number;
    models?: Record<string, number>;
    gradcam?: Record<string, number>;
  };
  device: string;
  device_name: string;
  clahe_clip_limit: number;
}

export interface Analysis {
  id: string;
  case_id: string;
  position: number;
  created_at: string;
  status: "pendente" | "concluida" | "falhou";
  error: string | null;
  image: { sha256: string; width: number; height: number; format: string };
  profile: string;
  predicted_class: ClassName | null;
  confidence: number | null;
  hsil_probability: number | null;
  priority: Priority | null;
  triage_rule: string | null;
  result: AnalysisResult | null;
  model_version: string | null;
  artifact_hashes: Record<string, string> | null;
  code_version: string | null;
  policy_version: string | null;
  policy_sha256: string | null;
  reviews: Review[];
  images: Record<string, string>;
  maps: Record<string, string>;
}

export interface CaseSummary {
  id: string;
  created_at: string;
  profile: string;
  priority: Priority;
  risk: number | null;
  n_cells: number;
  n_processed: number;
  n_failed: number;
  n_priority: number;
  n_inconclusive: number;
  n_reviewed: number;
  review_status: ReviewStatus;
  processing: boolean;
}

export interface CaseDetail extends CaseSummary {
  analyses: Analysis[];
}

export interface CaseCreated {
  case: CaseDetail;
  rejected: { filename: string; reason: string }[];
}

export interface Health {
  status: "ok" | "indisponivel";
  reason: string | null;
  device: string | null;
  device_name: string | null;
  model_version: string | null;
  code_version: string | null;
  artifacts: { name: string; ok: boolean; sha256: string | null }[];
}

export interface Profile {
  name: string;
  label: string;
  clahe_clip_limit: number;
  research_only: boolean;
}

export interface ReferenceMetric {
  dataset: string;
  classifier: string;
  metric: string;
  value: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n_cells: number | null;
}

export interface ModelsInfo {
  model_version: string;
  description: string | null;
  class_order: ClassName[];
  canonical_generation: {
    name: string;
    description: string;
    splits: Record<string, { n_cells: number }>;
  } | null;
  base_models: {
    key: string;
    display_name: string;
    architecture: string | null;
    explanation_method: string | null;
  }[];
  meta_model: { type: string | null };
  profiles: Profile[];
  default_profile: string;
  triage_policy: { version: string; sha256: string; hsil_threshold: number; entropy_threshold: number };
  artifact_hashes: Record<string, string>;
  reference_metrics: ReferenceMetric[];
  external_evaluation_available: boolean;
}

export interface Report {
  generated_at: string;
  case: CaseDetail;
  model_version: string;
  code_version: string;
  warnings: string[];
}

export interface AuditEvent {
  id: number;
  created_at: string;
  event_type: string;
  entity_type: string;
  entity_id: string;
  summary: string;
}

export interface AuditList {
  items: AuditEvent[];
  total: number;
  offset: number;
  limit: number;
}
