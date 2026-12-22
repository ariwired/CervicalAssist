import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, X } from "lucide-react";
import { forwardRef, useImperativeHandle, useState } from "react";
import { api } from "../api/client";
import type { Analysis, ClassName } from "../api/types";
import { dateTime } from "../lib/format";

/** Classes que a pessoa revisora pode escolher, na ordem dos atalhos. */
export const REVIEW_CLASSES: ClassName[] = ["NILM", "LSIL", "HSIL"];

/** Ações acionadas pelos atalhos de teclado da tela do caso. */
export interface ReviewPanelHandle {
  agree: () => void;
  startDisagree: () => void;
  choose: (index: number) => void;
  isChoosing: () => boolean;
}

/** Registro de concordância ou de correção da sugestão. */
export const ReviewPanel = forwardRef<ReviewPanelHandle, { analysis: Analysis }>(function ReviewPanel(
  { analysis },
  ref,
) {
  const queryClient = useQueryClient();
  const [choosing, setChoosing] = useState(false);
  const [selected, setSelected] = useState<ClassName | null>(null);
  const [justification, setJustification] = useState("");
  const suggested = analysis.predicted_class;
  const options = REVIEW_CLASSES.filter((c) => c !== suggested);

  const mutation = useMutation({
    mutationFn: (body: { agrees: boolean; final_class?: ClassName; justification?: string }) =>
      api.review(analysis.id, body),
    onSuccess: () => {
      setChoosing(false);
      setSelected(null);
      setJustification("");
      queryClient.invalidateQueries({ queryKey: ["case", analysis.case_id] });
      queryClient.invalidateQueries({ queryKey: ["cases"] });
    },
  });

  const agree = () => {
    if (!mutation.isPending && suggested) mutation.mutate({ agrees: true });
  };
  const startDisagree = () => {
    setChoosing(true);
    mutation.reset();
  };
  const choose = (index: number) => {
    const option = REVIEW_CLASSES[index];
    if (choosing && option && option !== suggested) setSelected(option);
  };
  useImperativeHandle(ref, () => ({ agree, startDisagree, choose, isChoosing: () => choosing }));

  const last = analysis.reviews[analysis.reviews.length - 1];
  return (
    <section aria-labelledby="titulo-revisao" className="card space-y-3 p-4">
      <h3 id="titulo-revisao" className="text-base font-semibold">
        Sua decisão
      </h3>
      {last && (
        <p className="text-sm">
          Última revisão em {dateTime(last.created_at)}:{" "}
          <strong>
            {last.agrees ? "concorda" : "discorda"} — classe final {last.final_class}
          </strong>
          {last.justification ? ` (“${last.justification}”)` : ""}. A sugestão do sistema ({suggested})
          permanece registrada.
        </p>
      )}
      {!choosing ? (
        <div className="flex flex-wrap gap-2">
          <button type="button" className="btn btn-primary" onClick={agree} disabled={mutation.isPending}>
            <Check aria-hidden="true" size={16} />
            Concordo <kbd className="rounded border border-current px-1 text-xs">A</kbd>
          </button>
          <button type="button" className="btn" onClick={startDisagree} disabled={mutation.isPending}>
            <X aria-hidden="true" size={16} />
            Discordo <kbd className="rounded border border-current px-1 text-xs">D</kbd>
          </button>
        </div>
      ) : (
        <form
          className="space-y-3"
          onSubmit={(e) => {
            e.preventDefault();
            if (selected) {
              mutation.mutate({
                agrees: false,
                final_class: selected,
                justification: justification.trim() || undefined,
              });
            }
          }}
        >
          <fieldset>
            <legend className="mb-1 text-sm font-medium">Qual classe você atribui a esta célula?</legend>
            <div className="flex flex-wrap gap-2">
              {options.map((name) => (
                <label key={name} className={`btn cursor-pointer ${selected === name ? "btn-primary" : ""}`}>
                  <input
                    type="radio"
                    name="classe-final"
                    className="sr-only"
                    checked={selected === name}
                    onChange={() => setSelected(name)}
                  />
                  {name}{" "}
                  <kbd className="rounded border border-current px-1 text-xs">
                    {REVIEW_CLASSES.indexOf(name) + 1}
                  </kbd>
                </label>
              ))}
            </div>
          </fieldset>
          <label className="block text-sm">
            Justificativa (opcional)
            <textarea
              className="field mt-1 block w-full"
              rows={2}
              maxLength={2000}
              value={justification}
              onChange={(e) => setJustification(e.target.value)}
            />
          </label>
          <div className="flex gap-2">
            <button type="submit" className="btn btn-primary" disabled={!selected || mutation.isPending}>
              Registrar discordância
            </button>
            <button type="button" className="btn" onClick={() => setChoosing(false)}>
              Cancelar
            </button>
          </div>
        </form>
      )}
      <p aria-live="polite" className="text-sm">
        {mutation.isSuccess && <span className="text-positive">Revisão registrada.</span>}
        {mutation.isError && <span className="text-priority">{(mutation.error as Error).message}</span>}
      </p>
      {analysis.reviews.length > 1 && (
        <details className="text-sm">
          <summary className="cursor-pointer text-muted">
            Histórico de revisões ({analysis.reviews.length})
          </summary>
          <ol className="mt-1 list-decimal space-y-0.5 pl-5">
            {analysis.reviews.map((r) => (
              <li key={r.id}>
                {dateTime(r.created_at)} — {r.agrees ? "concorda" : "discorda"}, classe final {r.final_class}
              </li>
            ))}
          </ol>
        </details>
      )}
    </section>
  );
});
