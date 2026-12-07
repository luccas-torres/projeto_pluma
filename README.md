# Pipeline de Deteccao, Segmentacao e Analise Espaco-Temporal de Plumas

## Estrutura
- `config/experiment.yaml`: parametros versionados, seeds e configuracoes de cada etapa.
- `data/metadata_template.json`: modelo de metadados geograficos, temporais e de captura.
- `src/preprocess.py`: extracao de quadros, registro de transformacoes (SHA-256 dos brutos) e divisao agrupada treino/validacao/teste.
- `src/super_resolution.py`: geracao de pares original vs. super-resolucao no conjunto de teste e metrica de artefatos de borda.
- `src/train_yolo.py`: treinamento reprodutivel, avaliacao em teste independente e inferencia com sobreposicao visual.
- `src/segment_sam.py`: segmentacao assistida por SAM a partir das caixas do YOLO, imagens de revisao e extracao de atributos aparentes.
- `src/temporal_analysis.py`: associacao temporal por distancia/IoU, calculo de deslocamento aparente e registro explicito de lacunas.
- `src/era5_integration.py`: download via CDS API, interpolacao espaco-temporal do ERA5 e projecao direcional no plano da camera.
- `src/gaussian_plume.py`: modelo fisico de dispersao de pluma gaussiana (Pasquill-Gifford) separado da medicao visual.
- `src/run_pipeline.py`: orquestrador ponta a ponta com manifesto de reprodutibilidade.

## Execucao
1. Instale dependencias: `pip install -r requirements.txt`
2. Preencha `data/metadata.json` com base em `data/metadata_template.json` e posicione os videos em `data/raw/`.
3. Execute a extracao de quadros: `python -m src.preprocess`
4. Anote os quadros (classe `plume`, mantendo negativos dificeis sem caixa) e configure `data/processed/yolo_dataset/data.yaml`.
5. Configure `~/.cdsapirc` para baixar o ERA5 via `src/era5_integration.py`.
6. Execute o fluxo completo: `python -m src.run_pipeline`
