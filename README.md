<p align="center">
  <h1 align="center">Awesome Medical AI</h1>
</p>

<p align="center">
  <a href="https://awesome.re"><img src="https://awesome.re/badge.svg" alt="Awesome"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://github.com/fabianofilho/awesome-medical-ai/stargazers"><img src="https://img.shields.io/github/stars/fabianofilho/awesome-medical-ai.svg?style=social" alt="Stars"></a>
  <a href="https://github.com/fabianofilho/awesome-medical-ai/network/members"><img src="https://img.shields.io/github/forks/fabianofilho/awesome-medical-ai.svg?style=social" alt="Forks"></a>
</p>

<p align="center">
  Uma lista curada de recursos incriveis para <strong>Inteligencia Artificial na Medicina</strong>: artigos cientificos, datasets, ferramentas, modelos pre-treinados, codigo pratico e competicoes.
</p>

---

## Novidades -- Semana de 28 nov - 5 dez 2026

> Adicionados automaticamente pela curadoria semanal (awesome-medical-ai).

### Papers (2 novos)

- [DiagRare-Bench: Separating Disease Priors from Patient Evidence in Language Models for Clinical Diagnosis](https://arxiv.org/abs/2612.01020) -- Benchmark que avalia como LLMs equilibram prevalência de doenças com evidência individual do paciente no diagnóstico clínico; 25 modelos open-weight testados em 984 casos de 82 doenças em nove sistemas orgânicos. (arXiv 2612.01020, Dez 2026)

- [Is medicine ready for agentic AI?](https://www.nature.com/articles/s41591-026-04795-8) -- Revisão anual da Nature Medicine que examina o avanço de sistemas de IA autônomos da descoberta de fármacos para fluxos hospitalares, discutindo supervisão clínica, segurança e responsabilidade. (David Adam, Nature Medicine, 3 Dez 2026)

### Ferramentas e Repositórios (3 novos)

- [MedGemma 2 (Google)](https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/) -- Nova versão open-source do modelo médico do Google, construída sobre Gemma 4; adiciona native tool calling para SQL/FHIR, grounding em fontes como PubMed, e dois tamanhos: 26B MoE para servidores e E4B para dispositivos móveis offline. (Google Research, 3 Dez 2026)

- [Sage-Med-Harness (Shanghai AI Lab)](https://arxiv.org/abs/2612.02356) -- Framework open-source para construção de agentes médicos a partir de 10.857+ componentes padronizados em 14 domínios clínicos; avaliado em cinco estudos de caso cobrindo oncologia, genômica, diagnóstico e patologia digital. (arXiv 2612.02356, Dez 2026)

- [Mediwhale Dr. Noon CVD — FDA 510(k)](https://www.visionmonday.com/eyecare/health-watch/article/mediwhale-announces-first-fda-510k-clearance-for-its-retinal-ai-cardiovascular-risk-assessment-software/) -- Clearance FDA para software que estima risco cardiovascular aterosclerótico em 10 anos a partir de imagens de fundo de olho; primeira aprovação da Mediwhale para avaliação de risco CV por IA retinal. (Dez 2026)

### Datasets

Sem novidades nesta semana.

### Eventos (1 novo)

- **NeurIPS 2026 — Workshops de IA Médica** -- 11-12 Dez 2026, Sydney (e Atlanta). Destaque para GenAI4Health 3ª edição (agentic systems, clinical trust, 12 Dez, Sydney) e Medical Reasoning with Vision Language Foundation Models (12 Dez, Sydney). [Programa oficial](https://blog.neurips.cc/2026/08/10/announcing-the-neurips-2026-workshops/)

---

---

## Indice

- [Papers](papers/) -- artigos cientificos por area
  - [Revisoes e Surveys](papers/reviews-surveys.md)
  - [Modelos Preditivos e EHR](papers/predictive-models-ehr.md)
  - [Imagem Medica](papers/medical-imaging.md)
  - [NLP em Saude](papers/nlp-health.md)
  - [ECG e Sinais](papers/ecg-signals.md)
  - [Drug Discovery](papers/drug-discovery.md)
  - [IA Explicavel (XAI)](papers/xai-health.md)
  - [Etica e Fairness](papers/ethics-fairness.md)
- [Ferramentas & Bibliotecas](tools/) -- softwares, libs, frameworks
  - [Imagem Medica](tools/imaging.md)
  - [Sobrevida e EHR](tools/survival-ehr.md)
  - [NLP](tools/nlp.md)
  - [Explicabilidade e Fairness](tools/explainability-fairness.md)
  - [Interoperabilidade](tools/interoperability.md)
- [Datasets](datasets/) -- conjuntos de dados por modalidade
  - [EHR](datasets/ehr.md)
  - [Imagem Medica](datasets/medical-imaging.md)
  - [Sinais](datasets/signals.md)
  - [Texto e NLP](datasets/nlp-text.md)
  - [Genomica](datasets/genomics.md)
  - [Farmacos](datasets/pharma.md)
- [Modelos Pre-treinados](models/) -- LLMs, visao, multimodal, sinais
  - [LLMs](models/llms.md)
  - [Visao](models/vision.md)
  - [Multimodal](models/multimodal.md)
  - [Sinais (ECG/EEG)](models/signals.md)
- [Mao na Massa & Codigo](hands-on/) -- tutoriais e notebooks
  - [Geral](hands-on/general.md)
  - [ECG e Sinais](hands-on/ecg-signals.md)
  - [Imagem Medica](hands-on/medical-imaging.md)
  - [NLP Clinico](hands-on/nlp-clinical.md)
  - [EHR e Tabulares](hands-on/ehr-tabular.md)
- [Competicoes](competitions/) -- ativas e historicas
- [Eventos & Conferencias](events/)

---

## Contribuindo

Suas contribuicoes sao sempre bem-vindas! Por favor, veja as [diretrizes de contribuicao](CONTRIBUTING.md) primeiro.

## Licenca

Este projeto esta licenciado sob a Licenca MIT -- veja o arquivo [LICENSE](LICENSE) para mais detalhes.
