import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Trash2, Upload } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";
import type { CaseCreated } from "../api/types";
import { PageHeader, useHealth } from "../components/Layout";

/** Tamanho máximo de um arquivo. */
export const MAX_BYTES = 10 * 1024 * 1024;
/** Número máximo de imagens por caso. */
export const MAX_FILES = 200;
/** Menor lado aceito, em pixels. */
export const MIN_SIDE = 32;
/** Maior lado aceito, em pixels. */
export const MAX_SIDE = 4096;
const ACCEPTED = ["image/png", "image/jpeg", "image/bmp", "image/tiff"];

/** Imagem escolhida e o motivo da recusa, se houver. */
export interface Candidate {
  file: File;
  url: string;
  problem: string | null;
}

/** Motivo de recusa por formato ou tamanho do arquivo. */
export function staticProblem(file: File): string | null {
  if (!ACCEPTED.includes(file.type)) return "Formato não aceito (use PNG, JPG, BMP ou TIFF).";
  if (file.size === 0) return "Arquivo vazio.";
  if (file.size > MAX_BYTES) return "Arquivo acima de 10 MB.";
  return null;
}

/** Motivo de recusa pelas dimensões da imagem. */
export function dimensionProblem(width: number, height: number): string | null {
  if (Math.min(width, height) < MIN_SIDE) return `Imagem muito pequena (${width}×${height} px).`;
  if (Math.max(width, height) > MAX_SIDE) return `Imagem muito grande (${width}×${height} px).`;
  return null;
}

/** Envio de imagens e criação de um caso. */
export function NewCasePage() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const health = useHealth();
  const models = useQuery({ queryKey: ["models"], queryFn: api.models, retry: false });
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [profile, setProfile] = useState("external");
  const [dragging, setDragging] = useState(false);
  const [rejected, setRejected] = useState<CaseCreated["rejected"]>([]);
  const input = useRef<HTMLInputElement>(null);
  const urls = useRef<string[]>([]);

  useEffect(() => () => urls.current.forEach((u) => URL.revokeObjectURL(u)), []);

  const addFiles = (list: FileList | File[]) => {
    const added = Array.from(list).map((file) => {
      const url = URL.createObjectURL(file);
      urls.current.push(url);
      return { file, url, problem: staticProblem(file) };
    });
    setCandidates((current) => [...current, ...added]);
  };

  const setProblem = (url: string, problem: string | null) =>
    setCandidates((current) => current.map((c) => (c.url === url && !c.problem ? { ...c, problem } : c)));

  const valid = useMemo(() => candidates.filter((c) => !c.problem), [candidates]);
  const tooMany = valid.length > MAX_FILES;
  const unavailable = health.data?.status !== "ok";

  const mutation = useMutation({
    mutationFn: () =>
      api.createCase(
        valid.map((c) => c.file),
        profile,
      ),
    onSuccess: (created) => {
      queryClient.invalidateQueries({ queryKey: ["cases"] });
      if (created.rejected.length > 0) {
        setRejected(created.rejected);
      }
      navigate(`/casos/${created.case.id}`, { state: { rejected: created.rejected } });
    },
  });

  const research = models.data?.profiles.filter((p) => p.research_only) ?? [];
  const selectedProfile = models.data?.profiles.find((p) => p.name === profile);

  return (
    <>
      <PageHeader title="Novo caso" />
      <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
        <section className="card p-4" aria-labelledby="titulo-envio">
          <h2 id="titulo-envio" className="mb-2 text-base font-semibold">
            Imagens das células
          </h2>
          <div
            className={`flex flex-col items-center gap-2 rounded-lg border-2 border-dashed p-6 text-center ${
              dragging ? "border-accent bg-routine-bg" : "border-line"
            }`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              addFiles(e.dataTransfer.files);
            }}
          >
            <Upload aria-hidden="true" size={28} className="text-muted" />
            <p className="text-sm">Arraste as imagens para cá ou</p>
            <button type="button" className="btn" onClick={() => input.current?.click()}>
              Selecionar arquivos
            </button>
            <input
              ref={input}
              type="file"
              multiple
              accept={ACCEPTED.join(",")}
              className="sr-only"
              aria-label="Selecionar imagens das células"
              onChange={(e) => {
                if (e.target.files) addFiles(e.target.files);
                e.target.value = "";
              }}
            />
            <p className="text-xs text-muted">
              Uma célula por imagem. PNG, JPG, BMP ou TIFF, até 10 MB cada, até {MAX_FILES} imagens por caso.
              Não envie imagens com dados que identifiquem pacientes.
            </p>
          </div>

          {candidates.length > 0 && (
            <ul
              className="mt-4 grid grid-cols-3 gap-3 sm:grid-cols-4 xl:grid-cols-6"
              aria-label="Imagens selecionadas"
            >
              {candidates.map((c) => (
                <li key={c.url} className={`card p-1 ${c.problem ? "border-priority" : ""}`}>
                  <img
                    src={c.url}
                    alt=""
                    className="aspect-square w-full rounded object-cover"
                    onLoad={(e) =>
                      setProblem(
                        c.url,
                        dimensionProblem(e.currentTarget.naturalWidth, e.currentTarget.naturalHeight),
                      )
                    }
                    onError={() => {
                      if (c.file.type !== "image/tiff")
                        setProblem(c.url, "O arquivo não pôde ser lido como imagem.");
                    }}
                  />
                  <p className="mt-1 truncate text-xs" title={c.file.name}>
                    {c.file.name}
                  </p>
                  {c.problem && (
                    <p className="text-xs font-medium text-priority" role="alert">
                      Rejeitada: {c.problem}
                    </p>
                  )}
                  <button
                    type="button"
                    className="mt-1 inline-flex items-center gap-1 text-xs text-muted underline"
                    onClick={() => setCandidates((current) => current.filter((x) => x.url !== c.url))}
                  >
                    <Trash2 aria-hidden="true" size={12} />
                    Remover<span className="sr-only"> {c.file.name}</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="card space-y-4 p-4" aria-labelledby="titulo-opcoes">
          <h2 id="titulo-opcoes" className="text-base font-semibold">
            Processamento
          </h2>
          <div className="text-sm">
            <p className="font-medium">Perfil de pré-processamento</p>
            <p className="mt-1 text-muted">
              Padrão: <strong>Externo</strong>. É o perfil indicado para qualquer imagem nova e aplica o
              realce de contraste padrão do sistema.
            </p>
          </div>
          <details className="text-sm">
            <summary className="cursor-pointer font-medium">Opções avançadas</summary>
            <fieldset className="mt-2 space-y-1">
              <legend className="sr-only">Perfil de pré-processamento</legend>
              <label className="flex items-center gap-2">
                <input
                  type="radio"
                  name="perfil"
                  checked={profile === "external"}
                  onChange={() => setProfile("external")}
                />
                Externo (padrão)
              </label>
              {research.map((p) => (
                <label key={p.name} className="flex items-center gap-2">
                  <input
                    type="radio"
                    name="perfil"
                    checked={profile === p.name}
                    onChange={() => setProfile(p.name)}
                  />
                  {p.label} — reprodução de pesquisa
                </label>
              ))}
            </fieldset>
            {selectedProfile?.research_only && (
              <p
                role="alert"
                className="card mt-2 border-inconclusive bg-inconclusive-bg p-2 text-xs text-inconclusive"
              >
                Perfil destinado apenas a reproduzir experimentos com as bases de pesquisa. Não use para
                imagens novas: ele informa ao modelo a base de origem, o que pode enviesar a sugestão.
              </p>
            )}
          </details>
          <p className="text-sm" aria-live="polite">
            {valid.length} imagem(ns) válida(s)
            {candidates.length - valid.length > 0 ? `, ${candidates.length - valid.length} rejeitada(s)` : ""}
            .
          </p>
          {tooMany && (
            <p role="alert" className="text-sm text-priority">
              Um caso aceita no máximo {MAX_FILES} imagens.
            </p>
          )}
          {mutation.isPending && (
            <div>
              <progress className="w-full" aria-label="Enviando imagens" />
              <p className="text-sm text-muted">Enviando {valid.length} imagem(ns)…</p>
            </div>
          )}
          {mutation.isError && (
            <p role="alert" className="text-sm text-priority">
              {(mutation.error as Error).message}
            </p>
          )}
          {rejected.length > 0 && (
            <ul className="text-sm text-priority">
              {rejected.map((r) => (
                <li key={r.filename}>
                  {r.filename}: {r.reason}
                </li>
              ))}
            </ul>
          )}
          <button
            type="button"
            className="btn btn-primary w-full"
            disabled={valid.length === 0 || tooMany || mutation.isPending || unavailable}
            onClick={() => mutation.mutate()}
          >
            Criar caso e analisar
          </button>
        </section>
      </div>
    </>
  );
}
