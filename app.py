"""
Dashboard — Recomendação de Filmes com Heurística Híbrida
Ciência de Dados · IFSULDEMINAS Campus Machado · Prof. Dr. Emerson A. Carvalho
Alunos: Carlos Eduardo de Souza Oliveira, João Paulo Ferreira, Rullian Jose Santos Custodio

Executar:  streamlit run app.py
"""
import io
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Recomendação de Filmes", page_icon="🎬", layout="wide")

PASTA = Path(__file__).parent / "data" / "raw"
URL_ML = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
GENEROS = ["Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary",
           "Drama", "Fantasy", "Film-Noir", "Horror", "IMAX", "Musical", "Mystery", "Romance",
           "Sci-Fi", "Thriller", "War", "Western"]
PESOS = {  # (alfa, beta, gama)
    "reformulada": {"frio": (0.4, 0.2, 0.4), "quente": (0.5, 0.3, 0.2)},
    "original": {"frio": (0.2, 0.3, 0.5), "quente": (0.5, 0.3, 0.2)},
}
LIMIAR_FRIO = 20


# ───────────────────────── 1-3. Coleta, limpeza e transformação ─────────────────────────
@st.cache_data(show_spinner="Carregando o MovieLens...")
def carregar_dados():
    # Coleta: usa os CSVs do repositório; se não existirem, baixa do GroupLens
    if not (PASTA / "ratings.csv").exists():
        PASTA.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL_ML) as resp:
            z = zipfile.ZipFile(io.BytesIO(resp.read()))
        for nome in ("ratings.csv", "movies.csv"):
            (PASTA / nome).write_bytes(z.read(f"ml-latest-small/{nome}"))
    ratings = pd.read_csv(PASTA / "ratings.csv")
    movies = pd.read_csv(PASTA / "movies.csv")

    # Limpeza
    ratings = (ratings.dropna()
               .sort_values("timestamp")
               .drop_duplicates(["userId", "movieId"], keep="last"))
    ratings = ratings[ratings["rating"].between(0.5, 5.0) & ratings["movieId"].isin(movies["movieId"])]
    movies = movies.drop_duplicates("movieId")

    # Transformação
    movies["ano"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    titulo = movies["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
    movies["titulo"] = titulo.str.replace(r"^(.*), (The|A|An)$", r"\2 \1", regex=True)
    dummies = movies["genres"].str.get_dummies("|").reindex(columns=GENEROS, fill_value=0)
    movies = pd.concat([movies, dummies.astype(np.int8)], axis=1)
    agg = ratings.groupby("movieId")["rating"].agg(n_avaliacoes="size", nota_media="mean")
    movies = movies.merge(agg, on="movieId", how="inner").reset_index(drop=True)  # só filmes avaliados

    ratings["data"] = pd.to_datetime(ratings["timestamp"], unit="s")
    # Partição temporal: as 20% avaliações mais recentes de cada usuário formam o teste
    ratings = ratings.sort_values(["userId", "timestamp"]).reset_index(drop=True)
    pos = ratings.groupby("userId").cumcount()
    n = ratings.groupby("userId")["userId"].transform("size")
    n_teste = np.maximum(1, np.round(0.2 * n)).astype(int)
    ratings["particao"] = np.where(pos >= n - n_teste, "teste", "treino")
    return ratings, movies


# ───────────────────────── 4. Modelagem: a heurística ─────────────────────────
class Heuristica:
    """Score = α·S_viz + β·S_gen + γ·S_pop, com seleção gulosa e limite por gênero."""

    def __init__(self, ratings, movies, lam=1.0):
        self.movies = movies
        self.col = {m: i for i, m in enumerate(movies["movieId"])}
        self.users = np.sort(ratings["userId"].unique())
        self.row = {u: i for i, u in enumerate(self.users)}
        R = np.zeros((len(self.users), len(movies)), dtype=np.float32)
        R[ratings["userId"].map(self.row).values, ratings["movieId"].map(self.col).values] = ratings["rating"].values
        self.R, self.M = R, (R > 0).astype(np.float32)
        normas = np.linalg.norm(R, axis=1, keepdims=True)
        self.Rn = R / np.where(normas == 0, 1, normas)
        self.G = movies[GENEROS].values.astype(np.float32)
        self.G_norma = np.linalg.norm(self.G, axis=1)
        self.lam = lam
        votos = self.M.sum(0)
        media = R.sum(0) / np.maximum(votos, 1)
        self.C = float(ratings["rating"].mean())
        self.m = float(np.percentile(votos[votos > 0], 90))
        self.votos = votos
        self.wr = votos / (votos + self.m) * media + self.m / (votos + self.m) * self.C  # nota ponderada IMDb

    def vetor_usuario(self, user_id):
        return self.R[self.row[user_id]].copy()

    def vetor_novo(self, notas: dict):
        r = np.zeros(len(self.movies), dtype=np.float32)
        for mid, nota in notas.items():
            r[self.col[mid]] = nota
        return r

    @staticmethod
    def _minmax(x, mask):
        lo, hi = x[mask].min(), x[mask].max()
        return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)

    def recomendar(self, r_u, n=10, k=30, versao="reformulada", pesos=None,
                   limite_genero=4, user_id=None, mascara=None):
        t0 = time.perf_counter()
        vistos = r_u > 0
        n_hist = int(vistos.sum())

        # Vizinhança: k usuários mais parecidos (cosseno)
        norma = np.linalg.norm(r_u)
        sims = self.Rn @ (r_u / norma) if norma > 0 else np.zeros(len(self.users), np.float32)
        if user_id is not None:
            sims[self.row[user_id]] = -np.inf
        viz = np.argpartition(-sims, k)[:k]
        viz = viz[np.argsort(-sims[viz])]
        s = np.clip(sims[viz], 0, None)
        Rv, Mv = self.R[viz], self.M[viz]
        n_viz = Mv.sum(0)

        # Perfil de gêneros (filmes com nota >= 4)
        perfil = (r_u >= 4).astype(np.float32) @ self.G

        if versao == "original":
            s_viz = Rv.sum(0) / np.maximum(n_viz, 1)                               # média simples
            s_gen = self.G @ (perfil > 0) / np.maximum(self.G.sum(1), 1)          # fração binária
        else:
            s_viz = (s @ Rv) / (self.lam + s @ Mv)                                  # ponderada e amortecida
            pn = np.linalg.norm(perfil)
            s_gen = (self.G @ perfil) / np.maximum(self.G_norma * pn, 1e-9)       # cosseno
        s_pop = self.wr.copy()

        cand = ~vistos if mascara is None else (~vistos & mascara)
        if versao != "original":  # min-max por usuário entre os candidatos
            s_viz, s_gen, s_pop = (self._minmax(x, cand) for x in (s_viz, s_gen, s_pop))

        perfil_tipo = "frio" if n_hist < LIMIAR_FRIO else "quente"
        a, b, c = pesos if pesos else PESOS[versao][perfil_tipo]
        score = a * s_viz + b * s_gen + c * s_pop

        idx = np.flatnonzero(cand)
        ordem = idx[np.lexsort((-self.wr[idx], -score[idx]))]  # desempate pela nota ponderada

        escolhidos, cont = [], np.zeros(len(GENEROS))
        for i in ordem:  # seleção gulosa com limite por gênero
            g = self.G[i] > 0
            if limite_genero and (cont[g] >= limite_genero).any():
                continue
            escolhidos.append(i)
            cont[g] += 1
            if len(escolhidos) == n:
                break
        ms = (time.perf_counter() - t0) * 1000

        e = np.array(escolhidos, dtype=int)
        media_viz = np.where(n_viz[e] > 0, Rv[:, e].sum(0) / np.maximum(n_viz[e], 1), np.nan)
        comuns = [", ".join(gn for gn, v, p in zip(GENEROS, self.G[i], perfil) if v and p) for i in e]
        df = pd.DataFrame({
            "movieId": self.movies["movieId"].values[e],
            "Filme": self.movies["titulo"].values[e],
            "Ano": self.movies["ano"].values[e],
            "Gêneros": self.movies["genres"].str.replace("|", ", ").values[e],
            "Score": score[e],
            "α·S_viz": a * s_viz[e], "β·S_gen": b * s_gen[e], "γ·S_pop": c * s_pop[e],
            "Vizinhos": [f"{int(x)}/{k}" for x in n_viz[e]],
            "Nota ponderada": self.wr[e],
        })
        df["Por quê?"] = [
            f"{int(nv)} de {k} vizinhos viram (média {mv:.1f})" if nv else "nenhum vizinho viu"
            for nv, mv in zip(n_viz[e], media_viz)
        ]
        df["Por quê?"] += [f"; gêneros em comum: {g}" if g else "" for g in comuns]
        info = {"n_hist": n_hist, "perfil": perfil_tipo, "pesos": (a, b, c), "ms": ms,
                "perfil_generos": pd.Series(perfil, index=GENEROS)}
        return df, info


@st.cache_resource(show_spinner="Montando a matriz usuário × filme...")
def modelo(somente_treino: bool):
    ratings, movies = carregar_dados()
    base = ratings[ratings["particao"] == "treino"] if somente_treino else ratings
    return Heuristica(base, movies)


# ───────────────────────── Resultados do relatório (Tabela 9 e ablação) ─────────────────────────
RESULTADOS = pd.DataFrame(
    [["Aleatório", 0.0015, 0.0006, 0.0018, 46.87, 0.623, 79.62, 0.838],
     ["Popularidade", 0.0569, 0.0495, 0.0742, 1.01, 0.998, 0.00, 0.793],
     ["Nota ponderada IMDb", 0.0546, 0.0437, 0.0676, 0.64, 0.998, 0.00, 0.775],
     ["Heurística original (T02)", 0.0096, 0.0163, 0.0147, 8.16, 0.969, 18.63, 0.848],
     ["Heurística reformulada", 0.0851, 0.0900, 0.1133, 3.28, 0.992, 0.08, 0.829]],
    columns=["Método", "Precision@10", "Recall@10", "nDCG@10", "Cobertura (%)", "Gini",
             "Cauda longa (%)", "Diversidade"],
)
ABLACAO = pd.DataFrame({
    "Variante": ["Completa", "Sem S_viz", "Sem S_gen", "Sem S_pop", "Só S_viz"],
    "nDCG@10": [0.1133, 0.0338, 0.1077, 0.1098, 0.1094],
})


def avaliar_ao_vivo(n_usuarios, semente=42):
    """Repete a avaliação no teste temporal para uma amostra de usuários."""
    ratings, movies = carregar_dados()
    mod = modelo(True)
    teste = ratings[(ratings["particao"] == "teste") & (ratings["rating"] >= 4)]
    rel = teste.groupby("userId")["movieId"].apply(set)
    rng = np.random.default_rng(semente)
    usuarios = rng.choice(rel.index.values, size=min(n_usuarios, len(rel)), replace=False)
    descontos = 1 / np.log2(np.arange(2, 12))
    linhas, recomendados = [], {m: set() for m in ["Aleatório", "Popularidade", "Heurística original (T02)", "Heurística reformulada"]}
    barra = st.progress(0.0, text="Avaliando...")
    for j, u in enumerate(usuarios):
        r_u = mod.vetor_usuario(u)
        cand = np.flatnonzero(r_u == 0)
        listas = {
            "Aleatório": mod.movies["movieId"].values[rng.choice(cand, 10, replace=False)],
            "Popularidade": mod.movies["movieId"].values[cand[np.argsort(-mod.votos[cand], kind="stable")[:10]]],
            "Heurística original (T02)": mod.recomendar(r_u, versao="original", user_id=u)[0]["movieId"].values,
            "Heurística reformulada": mod.recomendar(r_u, user_id=u)[0]["movieId"].values,
        }
        for metodo, lista in listas.items():
            acertos = np.array([m in rel[u] for m in lista], dtype=float)
            idcg = descontos[:min(len(rel[u]), 10)].sum()
            linhas.append({"Método": metodo, "Precision@10": acertos.mean(),
                           "Recall@10": acertos.sum() / len(rel[u]),
                           "nDCG@10": (acertos * descontos[:len(acertos)]).sum() / idcg})
            recomendados[metodo].update(lista)
        barra.progress((j + 1) / len(usuarios), text=f"Avaliando... {j + 1}/{len(usuarios)} usuários")
    barra.empty()
    res = pd.DataFrame(linhas).groupby("Método", sort=False).mean().reset_index()
    res["Cobertura (%)"] = [100 * len(recomendados[m]) / len(movies) for m in res["Método"]]
    return res


# ───────────────────────── Interface ─────────────────────────
ratings, movies = carregar_dados()

st.sidebar.title("🎬 Recomendação de Filmes")
st.sidebar.caption("Heurística híbrida · MovieLens ml-latest-small")
pagina = st.sidebar.radio("Página", ["📊 Visão geral dos dados", "🎯 Recomendador",
                                     "📈 Resultados da avaliação", "🧠 Heurística e pipeline"])
st.sidebar.divider()

# ---------- Página 1: visão geral ----------
if pagina.startswith("📊"):
    st.sidebar.subheader("Filtros")
    gen_sel = st.sidebar.multiselect("Gêneros", GENEROS, placeholder="Todos")
    ano_min, ano_max = int(movies["ano"].min()), int(movies["ano"].max())
    anos = st.sidebar.slider("Ano de lançamento", ano_min, ano_max, (ano_min, ano_max))
    min_aval = st.sidebar.slider("Mínimo de avaliações por filme", 1, 100, 1)
    notas = st.sidebar.slider("Faixa de notas", 0.5, 5.0, (0.5, 5.0), step=0.5)

    filtro_ano = movies["ano"].between(*anos) | ((anos == (ano_min, ano_max)) & movies["ano"].isna())
    f = movies[filtro_ano & (movies["n_avaliacoes"] >= min_aval)]
    if gen_sel:
        f = f[f[gen_sel].sum(axis=1) > 0]
    r = ratings[ratings["movieId"].isin(f["movieId"]) & ratings["rating"].between(*notas)]

    st.title("📊 Visão geral dos dados")
    c = st.columns(5)
    c[0].metric("Avaliações", f"{len(r):,}".replace(",", "."))
    c[1].metric("Usuários", r["userId"].nunique())
    c[2].metric("Filmes", f"{r['movieId'].nunique():,}".replace(",", "."))
    c[3].metric("Nota média", f"{r['rating'].mean():.2f}" if len(r) else "–")
    esp = 1 - len(r) / max(r["userId"].nunique() * r["movieId"].nunique(), 1)
    c[4].metric("Esparsidade", f"{esp:.1%}")

    if r.empty:
        st.warning("Nenhum dado com esses filtros.")
        st.stop()

    g1, g2 = st.columns(2)
    g1.plotly_chart(px.histogram(r, x="rating", nbins=10, title="Distribuição das notas",
                                 labels={"rating": "Nota"}), width="stretch")
    por_genero = f[GENEROS].sum().sort_values().reset_index()
    por_genero.columns = ["Gênero", "Filmes"]
    g2.plotly_chart(px.bar(por_genero, x="Filmes", y="Gênero", orientation="h",
                           title="Filmes por gênero"), width="stretch")

    g3, g4 = st.columns(2)
    g3.plotly_chart(px.histogram(f, x="n_avaliacoes", nbins=60, log_y=True,
                                 title="Cauda longa: avaliações por filme",
                                 labels={"n_avaliacoes": "Nº de avaliações"}), width="stretch")
    por_ano = r.groupby(r["data"].dt.year).size().reset_index(name="Avaliações")
    g4.plotly_chart(px.line(por_ano, x="data", y="Avaliações", markers=True,
                            title="Avaliações por ano", labels={"data": "Ano"}), width="stretch")

    if st.sidebar.checkbox("Mostrar tabela de filmes", value=True):
        st.subheader("Filmes mais avaliados (com os filtros)")
        tabela = f.sort_values("n_avaliacoes", ascending=False)[["titulo", "ano", "genres", "n_avaliacoes", "nota_media"]]
        st.dataframe(tabela.rename(columns={"titulo": "Filme", "ano": "Ano", "genres": "Gêneros",
                                            "n_avaliacoes": "Avaliações", "nota_media": "Nota média"}),
                     hide_index=True, width="stretch",
                     column_config={"Ano": st.column_config.NumberColumn(format="%d"),
                                    "Nota média": st.column_config.NumberColumn(format="%.2f")})
        filme = st.selectbox("Detalhar um filme (drill-down)", tabela["titulo"].head(200))
        mid = f.loc[f["titulo"] == filme, "movieId"].iloc[0]
        st.plotly_chart(px.histogram(ratings[ratings["movieId"] == mid], x="rating", nbins=10,
                                     title=f"Notas de {filme}", labels={"rating": "Nota"}),
                        width="stretch")

# ---------- Página 2: recomendador ----------
elif pagina.startswith("🎯"):
    st.sidebar.subheader("Usuário")
    tipo = st.sidebar.radio("Para quem recomendar?", ["Usuário da base", "Novo usuário (cold start)"])
    validacao = False
    if tipo == "Usuário da base":
        uid = st.sidebar.selectbox("ID do usuário", sorted(ratings["userId"].unique()), index=32)
        validacao = st.sidebar.checkbox("Modo validação (esconder os 20% mais recentes e conferir acertos)")
    else:
        populares = movies.sort_values("n_avaliacoes", ascending=False).head(400)
        rotulos = dict(zip(populares["titulo"] + " (" + populares["ano"].fillna(0).astype(int).astype(str) + ")",
                           populares["movieId"]))
        favoritos = st.sidebar.multiselect("Filmes que você gosta (nota 5)", list(rotulos),
                                           default=list(rotulos)[:0], placeholder="Escolha alguns filmes")

    st.sidebar.subheader("Heurística")
    versao = st.sidebar.radio("Versão", ["reformulada", "original"], horizontal=True,
                              format_func=lambda v: v.capitalize())
    n = st.sidebar.slider("Tamanho da lista (N)", 5, 30, 10)
    k = st.sidebar.slider("Vizinhos (k)", 5, 100, 30, step=5)
    manual = st.sidebar.checkbox("Ajustar pesos manualmente")
    pesos = None
    if manual:
        a = st.sidebar.slider("α (vizinhança)", 0.0, 1.0, 0.5, 0.05)
        b = st.sidebar.slider("β (gênero)", 0.0, 1.0, 0.3, 0.05)
        g = st.sidebar.slider("γ (popularidade)", 0.0, 1.0, 0.2, 0.05)
        tot = a + b + g or 1
        pesos = (a / tot, b / tot, g / tot)
    usar_limite = st.sidebar.checkbox("Limite por gênero", value=True)
    limite = st.sidebar.slider("Máx. filmes do mesmo gênero", 1, 10, 4) if usar_limite else 0
    so_generos = st.sidebar.multiselect("Recomendar só destes gêneros", GENEROS, placeholder="Todos")

    st.title("🎯 Recomendador")
    mod = modelo(validacao)
    mascara = (movies[so_generos].sum(axis=1) > 0).values if so_generos else None

    if tipo == "Usuário da base":
        r_u, user_id = mod.vetor_usuario(uid), uid
    else:
        if not favoritos:
            st.info("👈 Escolha na barra lateral alguns filmes de que você gosta para receber recomendações.")
            st.stop()
        r_u, user_id = mod.vetor_novo({rotulos[t]: 5.0 for t in favoritos}), None

    recs, info = mod.recomendar(r_u, n=n, k=k, versao=versao, pesos=pesos,
                                limite_genero=limite, user_id=user_id, mascara=mascara)

    c = st.columns(5 if validacao else 4)
    c[0].metric("Avaliações no histórico", info["n_hist"])
    c[1].metric("Perfil", info["perfil"].capitalize(), help=f"Frio = menos de {LIMIAR_FRIO} avaliações")
    c[2].metric("Pesos α / β / γ", "/".join(f"{p:.2g}" for p in info["pesos"]))
    c[3].metric("Tempo", f"{info['ms']:.1f} ms")
    if validacao:
        teste = ratings[(ratings["userId"] == uid) & (ratings["particao"] == "teste")]
        notas_teste = dict(zip(teste["movieId"], teste["rating"]))
        recs["No teste"] = [("✅ gostou" if notas_teste[m] >= 4 else "❌ não gostou") + f" ({notas_teste[m]:.1f})"
                            if m in notas_teste else "—" for m in recs["movieId"]]
        acertos = recs["No teste"].str.startswith("✅").sum()
        c[4].metric(f"Acertos no Top-{n}", f"{acertos}/{len(recs)}")

    st.subheader(f"Top-{len(recs)} recomendações")
    mostrar = recs.drop(columns=["movieId", "α·S_viz", "β·S_gen", "γ·S_pop"])
    st.dataframe(mostrar, hide_index=True, width="stretch",
                 column_config={"Ano": st.column_config.NumberColumn(format="%d"),
                                "Score": st.column_config.ProgressColumn(format="%.3f", min_value=0,
                                                                         max_value=float(max(recs["Score"].max(), 1))),
                                "Nota ponderada": st.column_config.NumberColumn(format="%.2f")})
    st.download_button("⬇️ Baixar recomendações (CSV)", recs.to_csv(index=False).encode(),
                       "recomendacoes.csv", "text/csv")

    g1, g2 = st.columns([3, 2])
    decomp = recs.melt(id_vars="Filme", value_vars=["α·S_viz", "β·S_gen", "γ·S_pop"],
                       var_name="Componente", value_name="Contribuição")
    fig = px.bar(decomp, x="Contribuição", y="Filme", color="Componente", orientation="h",
                 title="Decomposição do score")
    fig.update_yaxes(categoryorder="array", categoryarray=recs["Filme"][::-1])
    g1.plotly_chart(fig, width="stretch")
    pg = info["perfil_generos"][info["perfil_generos"] > 0].sort_values().reset_index()
    pg.columns = ["Gênero", "Filmes com nota ≥ 4"]
    g2.plotly_chart(px.bar(pg, x="Filmes com nota ≥ 4", y="Gênero", orientation="h",
                           title="Perfil de gêneros do usuário"), width="stretch")

    if tipo == "Usuário da base" and st.checkbox("Ver histórico do usuário"):
        base = ratings[(ratings["userId"] == uid) & ((ratings["particao"] == "treino") | (not validacao))]
        hist = base.merge(movies[["movieId", "titulo", "genres"]], on="movieId").sort_values("data", ascending=False)
        st.dataframe(hist[["data", "titulo", "genres", "rating"]].rename(
            columns={"data": "Data", "titulo": "Filme", "genres": "Gêneros", "rating": "Nota"}),
            hide_index=True, width="stretch")

# ---------- Página 3: resultados ----------
elif pagina.startswith("📈"):
    st.sidebar.subheader("Opções")
    metrica = st.sidebar.selectbox("Métrica", ["nDCG@10", "Precision@10", "Recall@10", "Cobertura (%)",
                                               "Diversidade", "Cauda longa (%)", "Gini"])
    metodos = st.sidebar.multiselect("Métodos", RESULTADOS["Método"].tolist(), default=RESULTADOS["Método"].tolist())
    mostrar_ablacao = st.sidebar.checkbox("Mostrar ablação dos componentes", value=True)

    st.title("📈 Resultados da avaliação")
    st.caption("Conjunto de teste temporal (20% avaliações mais recentes de cada usuário) · 592 usuários avaliados")
    ref = RESULTADOS.set_index("Método")
    h, p = ref.loc["Heurística reformulada"], ref.loc["Popularidade"]
    c = st.columns(4)
    c[0].metric("Precision@10", f"{h['Precision@10']:.4f}", f"{h['Precision@10'] / p['Precision@10'] - 1:+.0%} vs popularidade")
    c[1].metric("nDCG@10", f"{h['nDCG@10']:.4f}", f"{h['nDCG@10'] / p['nDCG@10'] - 1:+.0%} vs popularidade")
    c[2].metric("Cobertura", f"{h['Cobertura (%)']:.2f}%", f"{h['Cobertura (%)'] / p['Cobertura (%)']:.1f}× a popularidade")
    c[3].metric("Tempo por usuário", "2,3 ms", "meta: < 1 s", delta_color="off")
    st.success("✅ **Critério de sucesso atendido:** a heurística reformulada supera o aleatório e a popularidade "
               "em Precision@10 e nDCG@10 (p < 0,001, bootstrap pareado) e tem cobertura de catálogo maior "
               "que a da popularidade.")

    sel = RESULTADOS[RESULTADOS["Método"].isin(metodos)]
    fig = px.bar(sel, x="Método", y=metrica, color="Método", text_auto=".4f", title=f"{metrica} por método")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(sel, hide_index=True, width="stretch")

    if mostrar_ablacao:
        st.subheader("Ablação: o que cada componente contribui")
        st.plotly_chart(px.bar(ABLACAO, x="Variante", y="nDCG@10", text_auto=".4f", color="Variante"),
                        width="stretch")
        st.caption("A vizinhança é o sinal dominante (sem S_viz o nDCG cai 70%). S_gen e S_pop ajudam pouco "
                   "para usuários com histórico, mas importam no cold start.")

    st.divider()
    st.subheader("🔁 Reproduzir a avaliação agora")
    st.write("Roda a heurística ao vivo no conjunto de teste para uma amostra de usuários e compara com as linhas de base.")
    n_amostra = st.slider("Usuários na amostra", 50, 592, 150, step=50)
    if st.button("▶️ Rodar avaliação", type="primary"):
        ao_vivo = avaliar_ao_vivo(n_amostra)
        st.dataframe(ao_vivo, hide_index=True, width="stretch",
                     column_config={col: st.column_config.NumberColumn(format="%.4f")
                                    for col in ["Precision@10", "Recall@10", "nDCG@10"]})
        st.plotly_chart(px.bar(ao_vivo, x="Método", y="nDCG@10", color="Método", text_auto=".4f",
                               title=f"nDCG@10 ao vivo ({n_amostra} usuários)").update_layout(showlegend=False),
                        width="stretch")

# ---------- Página 4: heurística e pipeline ----------
else:
    etapa = st.sidebar.radio("Etapa", ["Heurística", "Coleta", "Limpeza", "Transformação", "Modelagem", "Resultados"])
    st.title("🧠 Heurística e pipeline")

    if etapa == "Heurística":
        st.latex(r"\text{Score}(u,f) = \alpha\,S_{viz} + \beta\,S_{gen} + \gamma\,S_{pop}")
        st.markdown("""
- **S_viz (vizinhança):** média das notas dos k = 30 usuários mais parecidos (cosseno), **ponderada pela similaridade e amortecida** (λ = 1).
- **S_gen (gênero):** **cosseno** entre os gêneros do filme e o perfil de gêneros do usuário (filmes com nota ≥ 4).
- **S_pop (popularidade):** nota ponderada do IMDb, com m = percentil 90 dos votos (≈ 25).
- Cada componente é normalizado por **min-max** entre os candidatos do usuário.
- **Pesos:** perfil quente (≥ 20 avaliações) 0,5 / 0,3 / 0,2 · perfil frio 0,4 / 0,2 / 0,4.
- **Seleção gulosa:** no máximo 4 filmes do mesmo gênero na lista.
""")
        st.subheader("O que mudou em relação ao Trabalho 02")
        st.dataframe(pd.DataFrame({
            "Aspecto": ["S_viz", "S_gen", "S_pop", "Normalização", "Pesos perfil frio"],
            "Trabalho 02": ["Média simples dos vizinhos", "Fração binária dos gêneros", "IMDb (m indefinido)",
                            "Não definida", "0,2 / 0,3 / 0,5"],
            "Reformulação": ["Média ponderada e amortecida", "Cosseno com o perfil", "IMDb com m = P90",
                             "Min-max por usuário", "0,4 / 0,2 / 0,4"],
            "Motivo": ["66,4% dos filmes têm ≤ 5 avaliações", "Índice binário quase constante",
                       "Mediana de 3 votos por filme", "Escalas diferentes", "+0,0125 nDCG (p < 0,001)"],
        }), hide_index=True, width="stretch")
    elif etapa == "Coleta":
        st.markdown(f"Dados do **MovieLens ml-latest-small** (GroupLens), avaliações de 1996 a 2018. "
                    f"Se os CSVs não estiverem em `data/raw/`, o app baixa de `{URL_ML}`.")
        c = st.columns(3)
        c[0].metric("Avaliações", f"{len(ratings):,}".replace(",", "."))
        c[1].metric("Usuários", ratings["userId"].nunique())
        c[2].metric("Filmes avaliados", f"{len(movies):,}".replace(",", "."))
    elif etapa == "Limpeza":
        st.dataframe(pd.DataFrame({
            "Verificação": ["Valores nulos", "Notas fora da escala", "Pares duplicados", "Avaliações órfãs",
                            "Títulos sem ano", "Filmes sem gênero", "Filmes sem avaliação"],
            "Encontrados": [0, 0, 0, 0, 13, 34, 18],
            "Ação": ["remover", "remover", "manter a mais recente", "remover", "ano = NaN, filme mantido",
                     "vetor de gêneros zerado", "fora do catálogo (9.742 → 9.724)"],
        }), hide_index=True, width="stretch")
    elif etapa == "Transformação":
        st.markdown("""
- Título limpo e **ano** extraído (`"Matrix, The (1999)"` → `The Matrix`, 1999).
- **19 colunas de gênero** (one-hot).
- **Matriz usuário × filme** densa (610 × 9.724) para a similaridade de cosseno.
- **Partição temporal:** as 20% avaliações mais recentes de cada usuário viram teste.
""")
        part = ratings["particao"].value_counts().reset_index()
        part.columns = ["Partição", "Avaliações"]
        st.plotly_chart(px.pie(part, names="Partição", values="Avaliações", hole=0.5), width="stretch")
    elif etapa == "Modelagem":
        st.markdown("""
1. Calcular a similaridade de cosseno do usuário com todos e reter os k mais parecidos.
2. Candidatos = filmes ainda não avaliados.
3. Calcular e normalizar S_viz, S_gen e S_pop.
4. Escolher os pesos pelo perfil (frio/quente).
5. Ordenar pelo score (desempate pela nota ponderada).
6. Percorrer a lista pulando filmes cujo gênero já apareceu 4 vezes, até N = 10.
7. Registrar a explicação de cada filme.

Parâmetros calibrados só na partição de validação; o teste foi usado uma única vez.
""")
    else:
        st.markdown("""
- **+50% de Precision@10** e **+53% de nDCG@10** sobre a popularidade.
- **Cobertura 3,3× maior** (319 filmes distintos contra 98).
- **2,3 ms por usuário**, bem abaixo da meta de 1 s.
- Limitação: o viés de popularidade ainda é forte (cauda longa pouco explorada).
""")
        st.info("Veja os gráficos na página **📈 Resultados da avaliação**.")

st.sidebar.divider()
st.sidebar.caption("IFSULDEMINAS · Ciência de Dados · 2026\n\nCarlos E. S. Oliveira · João P. Ferreira · Rullian J. S. Custodio")
