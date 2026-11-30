// Gera um clipe no app ElevenLabs (Image & Video) via Playwright MCP, logado no navegador do MCP.
// Pré-requisito: compositor no modo Vídeo com modelo, resolução e duração iguais aos do job e 1 geração (o script confere).
// O marcador de cfg abaixo recebe o JSON do job: start, prompt, target, model, resolution, duration.
// Depois: poolguard synth --board <roteiro> --import <target>.
async (page) => {
  const cfg = __CFG__;
  const generated = page.locator('video[src*="elevenlabsusercontent"]');
  await page.keyboard.press('Escape');
  const firstSrc = async () => (await generated.count()) ? await generated.first().getAttribute('src') : '';
  const before = await firstSrc();
  const failsBefore = await page.getByText('Falha na geração').count();
  await page.locator('input[type=file]').nth(0).setInputFiles(cfg.start);
  await page.waitForTimeout(4000);
  const box = page.locator('#image-video-prompt-box');
  await box.click();
  await page.keyboard.press('Control+A');
  await page.keyboard.press('Delete');
  await box.fill(cfg.prompt);
  await page.waitForTimeout(1000);
  const chosen = {
    model: (await page.getByTestId('image-video-model-picker-trigger').innerText()).trim(),
    resolution: (await page.getByRole('combobox', { name: 'Resolução' }).innerText()).trim(),
    duration: (await page.getByRole('combobox', { name: 'Duração' }).innerText()).trim(),
    count: (await page.getByRole('combobox', { name: 'Número de gerações' }).innerText()).trim(),
  };
  if (chosen.model !== cfg.model || chosen.resolution !== cfg.resolution || chosen.duration !== cfg.duration || chosen.count !== '1') {
    return { error: 'composer settings differ from the job', chosen };
  }
  const typed = await box.innerText();
  if (!typed.includes(cfg.prompt.slice(-60))) return { error: 'prompt not set', typed: typed.slice(-80) };
  await page.getByRole('button', { name: 'Gerar' }).click();
  await page.waitForTimeout(3000);
  const modal = page.getByRole('button', { name: 'Continuar com a Geração' });
  if (await modal.count()) await modal.click();
  const t0 = Date.now();
  while (Date.now() - t0 < 600000) {
    const busy = await page.getByText(/% concluído/).count();
    if ((await firstSrc()) !== before && busy === 0) break;
    if ((await page.getByText('Falha na geração').count()) > failsBefore) return { error: 'generation failed (not charged)', seconds: Math.round((Date.now() - t0) / 1000) };
    await page.waitForTimeout(5000);
  }
  if ((await firstSrc()) === before) return { error: 'no new video', seconds: Math.round((Date.now() - t0) / 1000) };
  await page.waitForTimeout(2000);
  await page.keyboard.press('Escape');
  await generated.first().click({ force: true });
  await page.waitForTimeout(2000);
  const [download] = await Promise.all([
    page.waitForEvent('download', { timeout: 60000 }),
    page.getByRole('button', { name: 'Baixar' }).first().click(),
  ]);
  await download.saveAs(cfg.target);
  await page.getByRole('button', { name: 'Fechar' }).first().click().catch(() => {});
  return { ok: true, seconds: Math.round((Date.now() - t0) / 1000), name: download.suggestedFilename() };
}
