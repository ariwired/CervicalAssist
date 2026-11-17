# API do CervicalAssist

Documento gerado a partir do esquema OpenAPI do serviço (`python scripts/export_openapi.py`). Com o serviço em execução, a documentação interativa fica em `/docs`.

Erros seguem o formato `{"error": {"code": "...", "message": "..."}}`, com mensagem em português e sem detalhes internos.

| Método | Rota | Descrição | Parâmetros | Resposta |
|---|---|---|---|---|
| GET | `/health` | Health | — | 200 HealthOut |
| GET | `/models` | Models | — | 200 ModelsOut |
| POST | `/cases` | Create Case | corpo: Body_create_case_cases_post | 201 CaseCreatedOut |
| GET | `/cases` | List Cases | priority, review_status, search | 200 CaseListOut |
| POST | `/analyses` | Create Analysis | corpo: Body_create_analysis_analyses_post | 201 AnalysisOut |
| GET | `/cases/{case_id}` | Get Case | case_id | 200 CaseOut |
| GET | `/cases/{case_id}/report` | Case Report | case_id | 200 ReportOut |
| GET | `/analyses/{analysis_id}` | Get Analysis | analysis_id | 200 AnalysisOut |
| GET | `/analyses/{analysis_id}/images/{name}` | Get Image | analysis_id, name | 200 objeto |
| GET | `/analyses/{analysis_id}/maps/{model}` | Get Map | analysis_id, model, opacity, mode | 200 objeto |
| POST | `/analyses/{analysis_id}/review` | Review | analysis_id, corpo: ReviewIn | 201 ReviewOut |
| GET | `/audit` | Audit | offset, limit, event_type, entity_id | 200 AuditListOut |

## Esquemas

### AnalysisOut

```json
{
  "id": {
    "type": "string",
    "title": "Id"
  },
  "case_id": {
    "type": "string",
    "title": "Case Id"
  },
  "position": {
    "type": "integer",
    "title": "Position"
  },
  "created_at": {
    "type": "string",
    "format": "date-time",
    "title": "Created At"
  },
  "status": {
    "type": "string",
    "title": "Status"
  },
  "error": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Error"
  },
  "image": {
    "additionalProperties": true,
    "type": "object",
    "title": "Image"
  },
  "profile": {
    "type": "string",
    "title": "Profile"
  },
  "predicted_class": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Predicted Class"
  },
  "confidence": {
    "anyOf": [
      {
        "type": "number"
      },
      {
        "type": "null"
      }
    ],
    "title": "Confidence"
  },
  "hsil_probability": {
    "anyOf": [
      {
        "type": "number"
      },
      {
        "type": "null"
      }
    ],
    "title": "Hsil Probability"
  },
  "priority": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Priority"
  },
  "triage_rule": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Triage Rule"
  },
  "result": {
    "anyOf": [
      {
        "additionalProperties": true,
        "type": "object"
      },
      {
        "type": "null"
      }
    ],
    "title": "Result"
  },
  "model_version": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Model Version"
  },
  "artifact_hashes": {
    "anyOf": [
      {
        "additionalProperties": true,
        "type": "object"
      },
      {
        "type": "null"
      }
    ],
    "title": "Artifact Hashes"
  },
  "code_version": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Code Version"
  },
  "policy_version": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Policy Version"
  },
  "policy_sha256": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Policy Sha256"
  },
  "reviews": {
    "items": {
      "$ref": "#/components/schemas/ReviewOut"
    },
    "type": "array",
    "title": "Reviews"
  },
  "images": {
    "additionalProperties": {
      "type": "string"
    },
    "type": "object",
    "title": "Images"
  },
  "maps": {
    "additionalProperties": {
      "type": "string"
    },
    "type": "object",
    "title": "Maps"
  }
}
```

### ArtifactStatus

```json
{
  "name": {
    "type": "string",
    "title": "Name"
  },
  "ok": {
    "type": "boolean",
    "title": "Ok"
  },
  "sha256": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Sha256"
  }
}
```

### AuditEventOut

```json
{
  "id": {
    "type": "integer",
    "title": "Id"
  },
  "created_at": {
    "type": "string",
    "format": "date-time",
    "title": "Created At"
  },
  "event_type": {
    "type": "string",
    "title": "Event Type"
  },
  "entity_type": {
    "type": "string",
    "title": "Entity Type"
  },
  "entity_id": {
    "type": "string",
    "title": "Entity Id"
  },
  "summary": {
    "type": "string",
    "title": "Summary"
  }
}
```

### AuditListOut

```json
{
  "items": {
    "items": {
      "$ref": "#/components/schemas/AuditEventOut"
    },
    "type": "array",
    "title": "Items"
  },
  "total": {
    "type": "integer",
    "title": "Total"
  },
  "offset": {
    "type": "integer",
    "title": "Offset"
  },
  "limit": {
    "type": "integer",
    "title": "Limit"
  }
}
```

### CaseCreatedOut

```json
{
  "case": {
    "$ref": "#/components/schemas/CaseOut"
  },
  "rejected": {
    "items": {
      "$ref": "#/components/schemas/RejectedOut"
    },
    "type": "array",
    "title": "Rejected"
  }
}
```

### CaseListOut

```json
{
  "items": {
    "items": {
      "$ref": "#/components/schemas/CaseSummaryOut"
    },
    "type": "array",
    "title": "Items"
  },
  "total": {
    "type": "integer",
    "title": "Total"
  }
}
```

### CaseOut

```json
{
  "id": {
    "type": "string",
    "title": "Id"
  },
  "created_at": {
    "type": "string",
    "format": "date-time",
    "title": "Created At"
  },
  "profile": {
    "type": "string",
    "title": "Profile"
  },
  "priority": {
    "type": "string",
    "title": "Priority"
  },
  "risk": {
    "anyOf": [
      {
        "type": "number"
      },
      {
        "type": "null"
      }
    ],
    "title": "Risk"
  },
  "n_cells": {
    "type": "integer",
    "title": "N Cells"
  },
  "n_processed": {
    "type": "integer",
    "title": "N Processed"
  },
  "n_failed": {
    "type": "integer",
    "title": "N Failed"
  },
  "n_priority": {
    "type": "integer",
    "title": "N Priority"
  },
  "n_inconclusive": {
    "type": "integer",
    "title": "N Inconclusive"
  },
  "n_reviewed": {
    "type": "integer",
    "title": "N Reviewed"
  },
  "review_status": {
    "type": "string",
    "title": "Review Status"
  },
  "processing": {
    "type": "boolean",
    "title": "Processing"
  },
  "analyses": {
    "items": {
      "$ref": "#/components/schemas/AnalysisOut"
    },
    "type": "array",
    "title": "Analyses"
  }
}
```

### CaseSummaryOut

```json
{
  "id": {
    "type": "string",
    "title": "Id"
  },
  "created_at": {
    "type": "string",
    "format": "date-time",
    "title": "Created At"
  },
  "profile": {
    "type": "string",
    "title": "Profile"
  },
  "priority": {
    "type": "string",
    "title": "Priority"
  },
  "risk": {
    "anyOf": [
      {
        "type": "number"
      },
      {
        "type": "null"
      }
    ],
    "title": "Risk"
  },
  "n_cells": {
    "type": "integer",
    "title": "N Cells"
  },
  "n_processed": {
    "type": "integer",
    "title": "N Processed"
  },
  "n_failed": {
    "type": "integer",
    "title": "N Failed"
  },
  "n_priority": {
    "type": "integer",
    "title": "N Priority"
  },
  "n_inconclusive": {
    "type": "integer",
    "title": "N Inconclusive"
  },
  "n_reviewed": {
    "type": "integer",
    "title": "N Reviewed"
  },
  "review_status": {
    "type": "string",
    "title": "Review Status"
  },
  "processing": {
    "type": "boolean",
    "title": "Processing"
  }
}
```

### HealthOut

```json
{
  "status": {
    "type": "string",
    "enum": [
      "ok",
      "indisponivel"
    ],
    "title": "Status"
  },
  "reason": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Reason"
  },
  "device": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Device"
  },
  "device_name": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Device Name"
  },
  "model_version": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Model Version"
  },
  "code_version": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Code Version"
  },
  "artifacts": {
    "items": {
      "$ref": "#/components/schemas/ArtifactStatus"
    },
    "type": "array",
    "title": "Artifacts"
  }
}
```

### ModelsOut

```json
{
  "model_version": {
    "type": "string",
    "title": "Model Version"
  },
  "description": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Description"
  },
  "class_order": {
    "items": {
      "type": "string"
    },
    "type": "array",
    "title": "Class Order"
  },
  "canonical_generation": {
    "anyOf": [
      {
        "additionalProperties": true,
        "type": "object"
      },
      {
        "type": "null"
      }
    ],
    "title": "Canonical Generation"
  },
  "base_models": {
    "items": {
      "additionalProperties": true,
      "type": "object"
    },
    "type": "array",
    "title": "Base Models"
  },
  "meta_model": {
    "additionalProperties": true,
    "type": "object",
    "title": "Meta Model"
  },
  "profiles": {
    "items": {
      "$ref": "#/components/schemas/ProfileOut"
    },
    "type": "array",
    "title": "Profiles"
  },
  "default_profile": {
    "type": "string",
    "title": "Default Profile"
  },
  "triage_policy": {
    "additionalProperties": true,
    "type": "object",
    "title": "Triage Policy"
  },
  "artifact_hashes": {
    "additionalProperties": {
      "type": "string"
    },
    "type": "object",
    "title": "Artifact Hashes"
  },
  "reference_metrics": {
    "items": {
      "$ref": "#/components/schemas/ReferenceMetric"
    },
    "type": "array",
    "title": "Reference Metrics"
  },
  "external_evaluation_available": {
    "type": "boolean",
    "title": "External Evaluation Available"
  }
}
```

### ProfileOut

```json
{
  "name": {
    "type": "string",
    "title": "Name"
  },
  "label": {
    "type": "string",
    "title": "Label"
  },
  "clahe_clip_limit": {
    "type": "number",
    "title": "Clahe Clip Limit"
  },
  "research_only": {
    "type": "boolean",
    "title": "Research Only"
  }
}
```

### ReferenceMetric

```json
{
  "dataset": {
    "type": "string",
    "title": "Dataset"
  },
  "classifier": {
    "type": "string",
    "title": "Classifier"
  },
  "metric": {
    "type": "string",
    "title": "Metric"
  },
  "value": {
    "anyOf": [
      {
        "type": "number"
      },
      {
        "type": "null"
      }
    ],
    "title": "Value"
  },
  "ci_low": {
    "anyOf": [
      {
        "type": "number"
      },
      {
        "type": "null"
      }
    ],
    "title": "Ci Low"
  },
  "ci_high": {
    "anyOf": [
      {
        "type": "number"
      },
      {
        "type": "null"
      }
    ],
    "title": "Ci High"
  },
  "n_cells": {
    "anyOf": [
      {
        "type": "integer"
      },
      {
        "type": "null"
      }
    ],
    "title": "N Cells"
  }
}
```

### RejectedOut

```json
{
  "filename": {
    "type": "string",
    "title": "Filename"
  },
  "reason": {
    "type": "string",
    "title": "Reason"
  }
}
```

### ReportOut

```json
{
  "generated_at": {
    "type": "string",
    "format": "date-time",
    "title": "Generated At"
  },
  "case": {
    "$ref": "#/components/schemas/CaseOut"
  },
  "model_version": {
    "type": "string",
    "title": "Model Version"
  },
  "code_version": {
    "type": "string",
    "title": "Code Version"
  },
  "warnings": {
    "items": {
      "type": "string"
    },
    "type": "array",
    "title": "Warnings"
  }
}
```

### ReviewIn

```json
{
  "agrees": {
    "type": "boolean",
    "title": "Agrees"
  },
  "final_class": {
    "anyOf": [
      {
        "type": "string",
        "enum": [
          "HSIL",
          "LSIL",
          "NILM"
        ]
      },
      {
        "type": "null"
      }
    ],
    "title": "Final Class"
  },
  "justification": {
    "anyOf": [
      {
        "type": "string",
        "maxLength": 2000
      },
      {
        "type": "null"
      }
    ],
    "title": "Justification"
  }
}
```

### ReviewOut

```json
{
  "id": {
    "type": "integer",
    "title": "Id"
  },
  "created_at": {
    "type": "string",
    "format": "date-time",
    "title": "Created At"
  },
  "agrees": {
    "type": "boolean",
    "title": "Agrees"
  },
  "suggested_class": {
    "type": "string",
    "title": "Suggested Class"
  },
  "final_class": {
    "type": "string",
    "title": "Final Class"
  },
  "justification": {
    "anyOf": [
      {
        "type": "string"
      },
      {
        "type": "null"
      }
    ],
    "title": "Justification"
  }
}
```
