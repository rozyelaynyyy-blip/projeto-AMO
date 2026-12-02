# Impacto do detector de drift no CDCMS.CIL (Python)

Reimplementação em Python do CDCMS.CIL (Chiu & Minku, 2025), variante
CDCMS.CIL^GMean_OS, com o detector de drift como parâmetro. O código foi portado
de `CDCMS_CIL_GMean_OSUS.java`, do repositório dos autores
(<https://github.com/michaelchiucw/CDCMS.CIL>). As modificações estão descritas
na Seção 3.2 do relatório (`../Atividade AMO/relatorio.tex`).

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `cdcms_cil/model.py` | CDCMS.CIL (comitês NL, OL e NH, memória, recuperação de modelos) |
| `cdcms_cil/detectors.py` | ADWIN (original), DDM, HDDM_A, HDDM_W, DDM-OCI e "sem detector" |
| `cdcms_cil/streams.py` | Geradores SEA, STAGGER e Agrawal com drift e desbalanceamento |
| `cdcms_cil/clustream.py` | CluStream (portado do MOA) |
| `cdcms_cil/em.py` | EM com escolha do número de grupos por validação cruzada |
| `cdcms_cil/fastpredict.py` | Previsão Naive Bayes rápida, idêntica à do river |
| `cdcms_cil/evaluation.py` | Avaliação prequencial e métricas de detecção |
| `run_experiment.py` | Executa uma configuração (ou linhas de um arquivo de tarefas) |
| `make_jobs.py` | Gera a lista de configurações |
| `run_local.py` | Executa a lista em paralelo numa máquina |
| `analyze.py` | Gera tabelas e figuras do relatório |
| `cluster/` | Scripts do SLURM para o cluster do CIn |
| `results_piloto/` | Resultados do piloto local (1 semente) |

## Experimento

- Detectores: `adwin` (padrão do código original), `ddm`, `hddm_a`, `hddm_w`, `ddm_oci`, `none`.
- Streams: `sea`, `stagger`, `agrawal`; drift `abrupt` ou `gradual`.
- Razões de desbalanceamento (`--ir` = proporção da classe minoritária): 0.5, 0.2, 0.1.
- 6 detectores × 18 streams = 108 configurações por semente.

No piloto, cada execução levou de 5 a 80 minutos (média de 15) e usou até ~0,6 GB
de memória. As mais lentas são as com muitos alarmes (HDDM_W no Agrawal, DDM-OCI
no STAGGER balanceado), porque cada alarme dispara o agrupamento EM da memória.

## Rodando no cluster do CIn (Apuana)

O experimento completo foi executado no Apuana (`ssh apuana`, nó de login
`slurm-client1.cin.ufpe.br`). Passos:

1. Copie esta pasta para o cluster, por exemplo:

   ```bash
   rsync -az --exclude .venv --exclude 'results*' --exclude 'logs*' \
       experimento/ apuana:projeto-AMO-drift/experimento/
   ```

2. No nó de login, crie o ambiente (uma vez). O Apuana tem Python 3.10; o script
   instala o Python 3.12.3 na pasta do usuário com `uv` (precisa de internet,
   que o nó de login tem) e roda o teste automatizado:

   ```bash
   cd projeto-AMO-drift/experimento
   bash cluster/setup_env.sh
   ```

3. Submeta o experimento:

   ```bash
   bash cluster/submit.sh 1-10     # 10 sementes = 1.080 execuções
   ```

   A QOS da partição `short-simple` limita cada usuário a **4 jobs
   simultâneos, 48 CPUs e 64 GB**. Por isso o `submit.sh` divide a lista em 4
   fatias e submete 4 jobs de 12 CPUs; dentro de cada job, `run_local.py` roda 12
   execuções em paralelo. Variáveis opcionais: `NJOBS`, `CPUS`, `MEM`,
   `PARTITION`, `RESULTS_DIR`.

4. Acompanhe: `squeue -u $USER` e `ls results/*.json | wc -l` (meta: 1.080).
   Se algo falhar, rode o mesmo `submit.sh` de novo: execuções já concluídas
   são puladas.

5. Traga os resultados, gere as tabelas e figuras e recompile o relatório:

   ```bash
   rsync -az apuana:projeto-AMO-drift/experimento/results/ results/
   .venv/bin/python analyze.py --results results --out "../Atividade AMO/resultados"
   cd "../Atividade AMO" && latexmk -pdf relatorio.tex
   ```

Sem SLURM, use um nó com vários núcleos:

```bash
.venv/bin/python make_jobs.py --seeds 1-10 --out jobs.txt
.venv/bin/python run_local.py --jobs jobs.txt --workers 32
```

## Teste

```bash
.venv/bin/python tests/test_fastpredict.py
```
