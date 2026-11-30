# Pendências

**PEND-001 — Validar com a câmera real (30/11/2026)**
- O quê: as cenas de banco de vídeo são de propaganda e nenhuma mostra câmera alta e fixa num quintal com alguém entrando na água. O caso foi coberto com vídeo sintético (`synth-backyard-episodes`, `synth-backyard-day`; ver `docs/synthetic-video.md`) e uma cena real vista de cima (`overhead-dive-home-pool`), mas falta a gravação real na posição definitiva.
- Por que ficou: depende de instalar a câmera. Bancos de vídeo testados: Mixkit, Pixabay (API) e Pexels (emissão de chaves pausada); datasets de afogamento com CCTV (SwimID) exigem pedido formal.
- Como fechar: gravar com a câmera real (vazia, adulto entra, criança na borda, cachorro, noite) e entrar no `sim/scenarios.json` com zona e gabarito. Aceite: `poolguard sim` com ≥ 3 cenas reais de entrada com câmera alta e em ângulo. Observação: vista de cima, quem anda no deck quase não é detectado, então o "não dispara no deck" de `overhead-dive-home-pool` vem em parte da falta de detecção.

**PEND-002 — Alvo pequeno não é detectado: vista de cima e nadador distante (30/11/2026)**
- O quê: `garden-pool-overhead`, `crowded-overhead`, `overhead-lap-pool` e `far-swimmer` falham. Pessoas de 10–20 px vistas do alto: confiança máxima 0,22 (`yolo26s`, 960 px) e 0,43 (`yolo26m`, 1920 px, 0,9 s por quadro).
- Evidência: `out/sim-20261130-094646/report.md`; sonda por modelo e resolução (yolo26s/m, 960 a 1920 px).
- Como fechar: ajuste fino com imagens de piscina (Roboflow pool datasets) ou detecção por movimento na água combinada com o YOLO. Aceite: os quatro cenários PASS sem alarme falso nos vazios.

**PEND-003 — Decisão: criança sentada na borda com os pés na água (30/11/2026)**
- O quê: `kids-on-edge` hoje dispara (conta como dentro: o pé e o reflexo caem na zona).
- Dado novo (30/11): adulto sentado na borda com os pés na água **não** contou como dentro no `synth-backyard-day`, mas **contou** no `synth-backyard-episodes` (5,8 s de alarme) e no real `kids-on-edge`. A regra precisa ser explícita, não depender do ângulo.
- Decisão (30/11): **aviso leve** (notificação sem sirene) para quem está na borda; alarme completo só com o corpo na água.
- Como fechar: faixa de borda em volta da zona + fração da caixa sobre a água para separar "sentado na borda" de "dentro"; evento novo `edge_warning`. Calibrar com cenas de câmera alta (depende da PEND-001: a única cena de borda é distante e ao nível do chão). Aceite: `kids-on-edge` vira cenário `warning` e passa; cenários de entrada continuam disparando o alarme.

**PEND-004 — Alarme real pelo Home Assistant (30/11/2026)**
- O quê: o alarme é só bipe no PC, log e foto. Falta o sink que avisa o HA local (sirene, anúncio no Echo, notificação no celular).
- Decisão (30/11): é a próxima etapa.
- Como fechar: sink de webhook para o HA + automação lá; teste com o `demo`. Aceite: alarme da simulação chega ao celular em < 3 s.

**PEND-005 — Identificar quem entrou (30/11/2026)**
- O quê: hoje diferencia pessoa, cachorro e gato. Falta separar adulto de criança e reconhecer moradores para decidir quando tocar.
- Como fechar: classificar por tamanho/proporção relativo à zona calibrada; avaliar reconhecimento só para quem estiver de frente na entrada da área da piscina.

**PEND-006 — Entradas repetidas por troca de ID (30/11/2026)**
- O quê: o respingo faz o ByteTrack recriar IDs e o log registra a mesma pessoa várias vezes (`jump-water-level`: 7 entradas para 3 pessoas). O alarme não é afetado.
- Como fechar: testar BoT-SORT com ReID ou juntar IDs próximos no tempo e espaço. Aceite: entradas ≈ pessoas reais nos cenários.

**PEND-007 — Cenas com criança não podem ser sintéticas (30/11/2026)**
- O quê: o ElevenLabs bloqueou por moderação o trecho "criança pequena sozinha na borda" (não cobrado). Não insistimos em contornar o filtro; o trecho virou adulto na borda.
- Por que importa: criança é o caso central (PEND-003, PEND-005) e hoje só há cenas reais distantes (`kids-on-edge`).
- Como fechar: gravar com a câmera real (com consentimento do responsável) ou usar bases públicas licenciadas com crianças em piscina. Aceite: ≥ 2 cenários com criança entrando e na borda, câmera alta em ângulo.

**PEND-008 — Alerta de pessoa submersa (30/11/2026)**
- O quê: quem entra na água e some (respingo, mergulho) hoje só não zera a contagem por até 2,5 s (`gap_s`). Sumir por mais tempo sem ser visto saindo pelo deck é o sinal de afogamento e merece alerta próprio, mais grave que "piscina ocupada".
- Evidência: `synth-backyard-episodes`, mergulho em 18,75 s, corpo invisível de 19,25 a 20,4 s (detecções quadro a quadro); com `gap_s` = 1 s o alarme atrasava ~4 s.
- Como fechar: evento `submerged` quando um rastro some dentro da zona por mais de N s sem reaparecer fora; calibrar N com vídeo de mergulho e nado subaquático. Aceite: dispara no mergulho longo, não dispara em nado normal nem respingo.

**PEND-009 — Cachorro na água some em noite IR e compressão pesada (30/11/2026)**
- O quê: na matriz de robustez, `synth-backyard-episodes` falha só no trecho do cachorro em `night_ir` e `jpeg` (70/72 células passam). Visto de cima, nadando, o modelo COCO o chama de "airplane" (0,80) na noite IR e de "person"/"bench"/"umbrella" na compressão.
- Evidência: `out/robust-20261130-120938/report.md`; classes medidas quadro a quadro de 47,5 a 52 s.
- Como fechar: mesmo caminho da PEND-002 (ajuste fino com piscina, incluindo animais nadando e câmera noturna) ou detector de vocabulário aberto ("dog swimming", "person swimming"). Não afrouxar para "qualquer objeto na água": traz alarme falso com boia e folha. Aceite: matriz 72/72 sem novo alarme falso.
