import { expect, test, type Page } from "@playwright/test";
import { readdirSync } from "node:fs";
import { join, resolve } from "node:path";

// Roteiro da demonstração: caso interno (SIPaKMeD e Herlev), caso do CRIC em que
// o modelo erra, correção pela revisora, relatório e trilha de auditoria.

const DEMO_DIR = resolve(process.env.DEMO_DIR ?? join(process.cwd(), "..", "tcc", "defesa", "demo"));
const PAUSE = Number(process.env.DEMO_PAUSE_MS ?? 2500);

function images(folder: string): string[] {
  const dir = join(DEMO_DIR, folder);
  return readdirSync(dir)
    .filter((name) => /\.(png|bmp|jpe?g|tiff?)$/i.test(name))
    .sort()
    .map((name) => join(dir, name));
}

async function pause(page: Page, factor = 1) {
  await page.waitForTimeout(PAUSE * factor);
}

// Com DEMO_SHOTS, grava também capturas das telas principais, para os slides.
async function shot(page: Page, name: string) {
  if (process.env.DEMO_SHOTS) await page.screenshot({ path: join(process.env.DEMO_SHOTS, `${name}.png`) });
}

async function createCase(page: Page, files: string[]) {
  await page.getByRole("link", { name: "Novo caso" }).first().click();
  await expect(page.getByRole("heading", { name: "Novo caso" })).toBeVisible();
  await page.getByLabel("Selecionar imagens das células").setInputFiles(files);
  await expect(page.getByText(`${files.length} imagem(ns) válida(s)`)).toBeVisible();
  await pause(page);
  await page.getByRole("button", { name: "Criar caso e analisar" }).click();
  await expect(page.getByRole("heading", { name: /^Caso / })).toBeVisible();
  await expect(page.getByRole("button", { name: /^Célula \d+, sugestão/ })).toHaveCount(files.length);
}

test("demonstração da defesa", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Fila de trabalho" })).toBeVisible();
  await expect(page.getByRole("note", { name: "Aviso de uso" })).toBeVisible();
  await pause(page, 1.5);

  // Caso 1: células do teste interno. A HSIL do Herlev vai para a fila prioritária.
  await createCase(page, images("caso_interno"));
  await pause(page);
  await page
    .getByRole("button", { name: /sugestão HSIL/ })
    .first()
    .click();
  await expect(page.locator("#titulo-sugestao")).toContainText("HSIL");
  await pause(page, 1.5);
  await page.getByRole("button", { name: "Como o ensemble decidiu" }).click();
  await expect(page.getByRole("table", { name: /Contribuição de cada entrada/ })).toBeVisible();
  await shot(page, "01_caso_interno_hsil");
  await pause(page, 1.5);
  await page.getByRole("button", { name: /^Concordo/ }).click();
  await expect(page.getByText("Revisão registrada.")).toBeVisible();
  await pause(page);

  // Caso 2: imagem do CRIC. Uma célula HSIL da referência recebe a sugestão NILM.
  await createCase(page, images("caso_cric"));
  await pause(page);
  await page
    .getByRole("button", { name: /sugestão NILM/ })
    .first()
    .click();
  await expect(page.locator("#titulo-sugestao")).toContainText("NILM");
  await shot(page, "02_cric_sugestao_nilm");
  await pause(page, 2);
  await page.getByRole("button", { name: /^Discordo/ }).click();
  await page.getByRole("radio", { name: /^HSIL/ }).check({ force: true });
  await page.getByLabel("Justificativa (opcional)").fill("Classe de referência da base CRIC: HSIL.");
  await pause(page);
  await page.getByRole("button", { name: "Registrar discordância" }).click();
  await expect(page.getByText(/Última revisão em .* discorda/)).toBeVisible();
  await shot(page, "03_cric_discordancia");
  await pause(page, 1.5);

  await page.getByRole("link", { name: "Relatório do caso" }).click();
  await expect(page.getByRole("heading", { name: /Relatório do caso/ })).toBeVisible();
  await expect(page.getByText("Classe de referência da base CRIC: HSIL.")).toBeVisible();
  await shot(page, "04_relatorio");
  await pause(page, 2);

  await page.getByRole("link", { name: "Fila de trabalho" }).click();
  await expect(page.getByRole("table")).toBeVisible();
  await shot(page, "05_fila");
  await pause(page, 1.5);

  await page.getByRole("link", { name: "Auditoria" }).click();
  await expect(page.getByRole("cell", { name: "Revisão registrada" })).toHaveCount(2);
  await shot(page, "06_auditoria");
  await pause(page, 2);

  await page.getByRole("link", { name: "Sobre o modelo" }).click();
  await expect(page.getByText("Quando desconfiar da sugestão")).toBeVisible();
  await pause(page, 2);
});
