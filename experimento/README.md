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

## Rodando no cluster do CIn

1. Copie esta pasta para o cluster (por exemplo, `git clone` do repositório).
2. No nó de login, crie o ambiente (uma vez). Se o cluster usa *modules*,
   carregue antes um Python 3.10 ou mais novo (`module avail python`):

   ```bash
   cd experimento
   bash cluster/setup_env.sh
   ```

3. Veja as partições disponíveis com `sinfo -s` e submeta o experimento:

   ```bash
   PARTITION=nome_da_particao bash cluster/submit.sh 1-10     # 10 sementes
   ```

   Variáveis opcionais: `CHUNK` (configurações por tarefa, padrão 2) e
   `MAX_PARALLEL` (tarefas simultâneas, padrão 100). Os logs ficam em `logs/`.

4. Acompanhe: `squeue -u $USER` e `ls results/*.json | wc -l` (meta: 1.080).
   Se algo falhar, rode o mesmo `submit.sh` de novo: execuções já concluídas
   são puladas.

5. Gere as tabelas e figuras e recompile o relatório:

   ```bash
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
