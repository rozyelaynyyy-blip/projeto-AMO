# Impacto do detector de drift no CDCMS.CIL

Este trabalho avalia como a substituição do detector de *drift* altera o desempenho do CDCMS.CIL em fluxos de dados desbalanceados. O estudo compara ADWIN, DDM, HDDM-A, HDDM-W, DDM-OCI e uma versão sem detecção em streams artificiais com diferentes tipos de mudança de conceito e razões de desbalanceamento.

Esta implementação é uma adaptação do método apresentado no artigo de referência que foi usado no seminário da disciplina de Aprendizagem de Máquina em Ambientes Não Estacionários. O PDF do artigo completo está disponível em [`AprendizadoOnline.pdf`](Atividade%20AMO/AprendizadoOnline.pdf).

Trabalho desenvolvido no **Cusrso de Mestrado em Ciência da Computação do Centro de Informática da Universidade Federal de Pernambuco (CIn-UFPE)** por **Rozyelayny Nascimento** e **Letícia de Albuquerque S. Leitão**.

## Objetivo

Medir a influência dos detectores no G-Mean, no recall das classes, em alarmes falsos, *drifts* perdidos e atraso da detecção. Os testes usam os geradores SEA, STAGGER e Agrawal, com drifts abruptos e graduais e desbalanceamento de 0,5:0,5, 0,8:0,2 e 0,9:0,1.

## Estrutura

- `experimento/`: implementação em Python, configuração das execuções e scripts de análise.
- `Atividade AMO/`: relatório, apresentação e arquivos PDF produzidos.

## Reprodução

Crie o ambiente e instale as dependências:

```bash
cd experimento
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Gere as tarefas, execute o experimento e processe os resultados:

```bash
.venv/bin/python make_jobs.py --seeds 1-10 --out jobs.txt
.venv/bin/python run_local.py --jobs jobs.txt --workers 32
.venv/bin/python analyze.py --results results --out "../Atividade AMO/resultados"
```

No Windows, use `.venv\Scripts\python.exe` no lugar de `.venv/bin/python`.

As instruções detalhadas para execução local, cluster SLURM e testes estão em [`experimento/README.md`](experimento/README.md).
