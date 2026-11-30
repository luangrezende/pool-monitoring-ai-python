# pool-monitoring-ai-python (PoolGuard)

Segurança de piscina de casa: câmera fixa, YOLO (pessoa, cachorro, gato), zona da água, alarme. Python 3.12 + uv,
Ultralytics (YOLO26 + ByteTrack), OpenCV. Repositório público: nada pessoal (imagem da casa real, IP de câmera,
credencial) entra no git.

## Comandos
- Rodar: `run.cmd` (câmera simulada + monitor com janela e alarme sonoro; `--scenario ID`, `--no-sound`, `--duration N`)
- Testes: `uv run pytest`
- Lint: `uv run ruff check .` e `uv run ruff format .`
- Simulação com relatório PASS/FAIL: `uv run poolguard sim --record` (saída em `out/sim-*/report.md`; `--perturb noise` etc.)
- Robustez (cenário × noite, chuva, ruído, compressão, baixa resolução, 3 fps): `uv run poolguard robustness`
- Ao vivo pela câmera simulada, julgado pelo gabarito, com atraso: `uv run poolguard live-test --scenario synth-backyard-episodes`
- Buscar cenas novas: `uv run poolguard candidates "backyard pool" "pool jump"` (Pixabay; precisa de `PIXABAY_API_KEY` no ambiente; mede se a câmera é fixa)
- Vídeo sintético longo (pago, ElevenLabs): `uv run --group gen poolguard synth` mostra o plano; gerar só com `--yes --budget N` autorizado pelo dono (`ELEVENLABS_API_KEY` própria deste projeto; a API exige plano Pro, o app usa `--manual`)
- Câmera real: `uv run poolguard zone --source <url> --out zone.json` e depois `uv run poolguard watch --source <url> --zone zone.json`

## Arquitetura e convenções
- `poolguard/sources.py`: arquivo (tempo de mídia, reproduzível) e stream ao vivo (thread que guarda só o último quadro).
- `poolguard/detector.py`: YOLO + rastreador → `Observation`, com o ponto de âncora no pé da caixa.
- `poolguard/monitor.py`: lógica pura. O alarme segue a ocupação da zona, não o ID do rastreador.
- `poolguard/alarms.py`: saídas (console, JSONL, foto, som). Integração com o Home Assistant entra aqui como novo sink.
- `sim/scenarios.json`: cenários com zona e resultado esperado. Só câmera fixa; vídeos baixados, nunca commitados.

## Regras
- Cenário novo só com câmera parada (medir movimento antes) e licença que permita uso.
- Não afrouxar cenário que falha para passar; falha conhecida fica visível no relatório.
- GPU pode estar ocupada por outros processos: padrão `--device cpu`.
