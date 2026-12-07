# 🎬 Recomendação de Filmes com Heurística Híbrida

Trabalho Final de Ciência de Dados, IFSULDEMINAS Campus Machado (Prof. Dr. Emerson A. Carvalho).
Alunos: Carlos Eduardo de Souza Oliveira, João Paulo Ferreira, Rullian Jose Santos Custodio.

Dashboard em Streamlit com a heurística `Score = α·S_viz + β·S_gen + γ·S_pop` aplicada ao MovieLens ml-latest-small.

## Executar localmente
```bash
pip install -r requirements.txt
streamlit run app.py
```
Abre em http://localhost:8501. Os CSVs ficam em `data/raw/`; se não existirem, o app baixa do GroupLens.

## Páginas
| Página | Barra lateral | Área principal |
|---|---|---|
| Visão geral dos dados | gêneros, ano, mín. de avaliações, notas, tabela | KPIs, 4 gráficos, tabela e drill-down por filme |
| Recomendador | usuário da base ou novo, modo validação, versão, N, k, pesos, limite por gênero | Top-N com score e "Por quê?", decomposição do score, perfil de gêneros, CSV |
| Resultados da avaliação | métrica, métodos, ablação | KPIs, critério de sucesso, gráficos, avaliação ao vivo (botão) |
| Heurística e pipeline | etapa | fórmula, reformulação, limpeza, transformação, modelagem |

## Publicar no Streamlit Community Cloud
1. Envie esta pasta para um repositório público no GitHub.
2. Acesse https://share.streamlit.io, entre com o GitHub e clique em **Create app**.
3. Escolha o repositório, a branch `main` e o arquivo `app.py` e clique em **Deploy**.
4. Copie o link `https://....streamlit.app` para a capa do relatório e a entrega no GSA.

Dados: MovieLens (HARPER; KONSTAN, 2015), uso acadêmico com citação da fonte.
