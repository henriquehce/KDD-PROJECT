"""
============================================================
  KDD - Unidades de Conservação do Brasil
  Disciplina: Inteligência Artificial II - UNIVALI
  Prof. Rafael Ballottin Martins | Abril 2026
============================================================
  Grupo:
    Henrique Cipriani        - henriquecipriani@edu.univali.br
    Henrique Reis             - henriquereis@edu.univali.br
    Julia Beatriz Adão        - jubza@edu.univali.br
    Vinícius Marques Kunz     - vinicius.8806390@edu.univali.br
    Eduardo Mateus Ferreira   - edmferreira@edu.univali.br
    Marco Antonio Martins Akerman - marco.akerman@edu.univali.br
============================================================
  Pergunta de pesquisa:
    "Como a extensão territorial das Unidades de Conservação
    se correlaciona com o IDH, o PIB per capita e o desmatamento
    nos estados brasileiros, e quais padrões emergem entre as
    cinco grandes regiões do país?"
============================================================
  Arquivo necessário (na mesma pasta que este script):
    - Dados_do_projeto.xlsx   (base consolidada por estado/região)
============================================================
  Instalar dependências (executar uma vez no terminal):
    pip install pandas openpyxl scikit-learn scipy matplotlib seaborn
============================================================
"""

# ─── IMPORTS ─────────────────────────────────────────────────────────────────
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings("ignore")

# ─── PALETA DE CORES ──────────────────────────────────────────────────────────
CORES_REGIAO = {
    "Norte":        "#1565C0",
    "Nordeste":     "#2E7D32",
    "Centro-Oeste": "#F57F17",
    "Sudeste":      "#6A1B9A",
    "Sul":          "#C62828",
}
CORES_CLUSTER = {0: "#78909C", 1: "#1B5E20", 2: "#E65100", 3: "#1565C0"}
VERDE = "#1F5C2E"

# ─── CAMINHO DO ARQUIVO ───────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
XLSX_PATH = os.path.join(BASE_DIR, "Dados_do_projeto.xlsx")

# ─── ETAPA 1: SELEÇÃO E INTEGRAÇÃO ───────────────────────────────────────────
print("=" * 60)
print("ETAPA 1 – Seleção e Integração das Bases")
print("=" * 60)

# Aba "Por Estado": linha 0 = título geral (ignorar), linha 1 = cabeçalho
ws_estado = pd.read_excel(XLSX_PATH, sheet_name="🗺️ Por Estado", header=1)

# Limpar nomes de colunas (remover quebras de linha)
ws_estado.columns = [str(c).strip().replace("\n", " ") for c in ws_estado.columns]

# Renomear para nomes internos
RENAME = {
    "UF":                   "UF",
    "ESTADO":               "ESTADO",
    "REGIÃO":               "REGIAO",
    "ÁREA (km²)":           "AREA_ESTADO_KM2",
    "POPULAÇÃO 2022":       "POPULACAO",
    "UCs FEDERAIS":         "QTD_FEDERAL",
    "UCs ESTADUAIS":        "QTD_ESTADUAL",
    "Nº TOTAL UCs":         "QTD_UCS",
    "ÁREA UCs (ha)":        "AREA_PROTEGIDA_HA",
    "% ÁREA PROTEGIDA":     "PERC_AREA_PROTEGIDA",
    "IDH 2021":             "IDH",
    "CLASSE IDH":           "CLASSE_IDH",
    "PIB pc 2022 (R$)":     "PIB_PC",
    "NÍVEL PROTEÇÃO":       "NIVEL_PROT",
    "CLIMA PREDOMINANTE":   "CLIMA",
    "BIOMA PREDOMINANTE":   "BIOMA",
    "DESMAT. 2023 (km²)":   "DESMATAMENTO",
    "PRESSÃO AMBIENTAL":    "PRESSAO_AMBIENTAL",
    "UCs/ 100k km²":        "DENSIDADE_UCS",
    "DENS. POP. (hab/km²)": "DENS_POP",
}
ws_estado = ws_estado.rename(columns=RENAME)

# Manter apenas linhas com UF válida (2 letras)
base = ws_estado[ws_estado["UF"].astype(str).str.match(r"^[A-Z]{2}$")].copy().reset_index(drop=True)

# Converter colunas numéricas
num_cols = ["AREA_ESTADO_KM2","POPULACAO","QTD_FEDERAL","QTD_ESTADUAL","QTD_UCS",
            "AREA_PROTEGIDA_HA","PERC_AREA_PROTEGIDA","IDH","PIB_PC",
            "DESMATAMENTO","DENSIDADE_UCS","DENS_POP"]
for col in num_cols:
    if col in base.columns:
        base[col] = pd.to_numeric(base[col], errors="coerce")

base["AREA_ESTADO_HA"] = base["AREA_ESTADO_KM2"] * 100  # km² → ha

print(f"Estados carregados: {len(base)}")
print(base[["UF","ESTADO","REGIAO","QTD_UCS",
            "PERC_AREA_PROTEGIDA","IDH","PIB_PC","DESMATAMENTO"]].to_string(index=False))

# ─── ETAPA 2: PRÉ-PROCESSAMENTO ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 2 – Pré-processamento")
print("=" * 60)

nulos = base[["PERC_AREA_PROTEGIDA","IDH","PIB_PC","DESMATAMENTO"]].isna().sum()
print("\nValores nulos por coluna:")
print(nulos.to_string())

# Imputar nulos pela mediana da região
for col in ["PERC_AREA_PROTEGIDA","IDH","PIB_PC","DESMATAMENTO"]:
    if base[col].isna().any():
        for reg in base["REGIAO"].unique():
            mask_reg  = base["REGIAO"] == reg
            mask_null = mask_reg & base[col].isna()
            if mask_null.any():
                mediana = base.loc[mask_reg, col].median()
                base.loc[mask_null, col] = mediana
                print(f"  {col} | {reg}: {mask_null.sum()} nulo(s) → mediana = {mediana:.4f}")

print(f"\nBase pronta: {len(base)} estados/UF")

# ─── ETAPA 3: ANÁLISE EXPLORATÓRIA ───────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 3 – Análise Exploratória por Região")
print("=" * 60)

resumo_regiao = base.groupby("REGIAO").agg(
    N_ESTADOS       = ("UF",                  "count"),
    QTD_UCS_TOTAL   = ("QTD_UCS",             "sum"),
    PERC_PROT_MEDIO = ("PERC_AREA_PROTEGIDA",  "mean"),
    IDH_MEDIO       = ("IDH",                  "mean"),
    PIB_PC_MEDIO    = ("PIB_PC",               "mean"),
    DESMAT_TOTAL    = ("DESMATAMENTO",          "sum"),
).round(2)

print("\nResumo por região geográfica:")
print(resumo_regiao.to_string())

# ─── ETAPA 4a: CLUSTERING K-MEANS ────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 4a – Clustering K-Means")
print("=" * 60)

features = ["QTD_UCS","AREA_PROTEGIDA_HA","PERC_AREA_PROTEGIDA",
            "AREA_ESTADO_HA","QTD_FEDERAL","QTD_ESTADUAL",
            "IDH","PIB_PC","DESMATAMENTO"]
X        = base[features].fillna(0)
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nSilhouette Score por número de clusters:")
scores = {}
for k in range(2, 7):
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    score  = silhouette_score(X_scaled, labels)
    scores[k] = score
    print(f"  k={k} → {score:.4f}")

k_best      = max(scores, key=scores.get)
print(f"\nMelhor k = {k_best}  (Silhouette = {scores[k_best]:.4f})")

km_final        = KMeans(n_clusters=k_best, random_state=42, n_init=10)
base["CLUSTER"] = km_final.fit_predict(X_scaled)

print("\nEstados por cluster:")
for c in sorted(base["CLUSTER"].unique()):
    grupo      = base[base["CLUSTER"] == c]
    ufs        = ", ".join(grupo["UF"].tolist())
    perc_medio = grupo["PERC_AREA_PROTEGIDA"].mean()
    idh_medio  = grupo["IDH"].mean()
    print(f"  Cluster {c} ({len(grupo)} estados) | % Prot.: {perc_medio:.1f}% | IDH: {idh_medio:.3f}")
    print(f"    UFs: {ufs}")

# ─── ETAPA 4b: REGRAS DE ASSOCIAÇÃO ──────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 4b – Regras de Associação")
print("=" * 60)

base["ALTA_PROT"]   = base["PERC_AREA_PROTEGIDA"] >= 20
base["ALTO_IDH"]    = base["IDH"]          >= base["IDH"].median()
base["ALTO_PIB"]    = base["PIB_PC"]       >= base["PIB_PC"].median()
base["ALTO_DESMAT"] = base["DESMATAMENTO"] >  base["DESMATAMENTO"].median()
base["TEM_FEDERAL"] = base["QTD_FEDERAL"]  >  0

total = len(base)

regras = [
    ("UC Federal presente",         base["TEM_FEDERAL"],  base["ALTA_PROT"]),
    ("Alta proteção → Alto IDH",    base["ALTA_PROT"],    base["ALTO_IDH"]),
    ("Alta proteção → Alto PIB",    base["ALTA_PROT"],    base["ALTO_PIB"]),
    ("Alta proteção → Baixo Desmat",base["ALTA_PROT"],   ~base["ALTO_DESMAT"]),
    ("Alto Desmat. → Baixo IDH",    base["ALTO_DESMAT"], ~base["ALTO_IDH"]),
]

print(f"\n{'Regra':<35} | {'Suporte':>8} | {'Confiança':>10} | {'Lift':>6}")
print("-" * 70)
resultados_regras = []
for nome, ant, cons in regras:
    sup  = (ant & cons).sum() / total
    conf = sup / (ant.sum() / total) if ant.sum() > 0 else 0
    lift = conf / (cons.sum() / total) if cons.sum() > 0 else 0
    print(f"{nome:<35} | {sup:>8.3f} | {conf:>10.3f} | {lift:>6.2f}")
    resultados_regras.append((nome, sup, conf, lift))

# Qui-quadrado: Região × Alta proteção
tabela_chi = pd.crosstab(base["REGIAO"], base["ALTA_PROT"])
chi2, p_chi, dof, _ = stats.chi2_contingency(tabela_chi)
print(f"\nQui-quadrado (Região × Alta proteção ≥ 20%):")
print(f"  χ² = {chi2:.2f} | p-value = {p_chi:.6f} | gl = {dof}")
print("  → SIGNIFICATIVO (p < 0,05)" if p_chi < 0.05 else "  → Não significativo (p ≥ 0,05)")

# ─── ETAPA 4c: CORRELAÇÃO DE SPEARMAN ────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 4c – Correlação de Spearman")
print("=" * 60)

pares = [
    ("QTD_UCS",             "PERC_AREA_PROTEGIDA", "Nº UCs × % Área Protegida"),
    ("PERC_AREA_PROTEGIDA", "IDH",                  "% Área Protegida × IDH Estadual"),
    ("PERC_AREA_PROTEGIDA", "PIB_PC",               "% Área Protegida × PIB per capita"),
    ("PERC_AREA_PROTEGIDA", "DESMATAMENTO",          "% Área Protegida × Desmatamento"),
    ("DESMATAMENTO",        "IDH",                   "Desmatamento × IDH Estadual"),
    ("IDH",                 "PIB_PC",                "IDH × PIB per capita"),
]

print(f"\n{'Par de variáveis':<42} | {'ρ':>6} | {'p-value':>10} | Significância")
print("-" * 80)
resultados_corr = []
for x, y, label in pares:
    mask = base[x].notna() & base[y].notna()
    rho, p = stats.spearmanr(base.loc[mask, x], base.loc[mask, y])
    sig = "** p<0,01" if p < 0.01 else ("* p<0,05" if p < 0.05 else "n.s.")
    print(f"{label:<42} | {rho:>+6.3f} | {p:>10.6f} | {sig}")
    resultados_corr.append((label, rho, p, sig))

# ─── ETAPA 5: GERAÇÃO DE GRÁFICOS ────────────────────────────────────────────
print("\n" + "=" * 60)
print("ETAPA 5 – Geração de Gráficos")
print("=" * 60)

plt.rcParams["figure.facecolor"] = "white"

# Auxiliar: pegar rho de um par pelo label
def get_rho(keyword):
    return next((r for r in resultados_corr if keyword in r[0]), ("", 0, 1, "n.s."))

# ── 1. Barras: % Área Protegida por Região ───────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
regioes = resumo_regiao.index.tolist()
percs   = resumo_regiao["PERC_PROT_MEDIO"].tolist()
cores   = [CORES_REGIAO.get(r, "#78909C") for r in regioes]
bars = ax.bar(regioes, percs, color=cores)
for bar, val in zip(bars, percs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
            f"{val:.1f}%", ha="center", fontweight="bold", fontsize=10)
ax.set_ylabel("% Área Protegida Média por Estado")
ax.set_title("% de Área Protegida por Região Geográfica – Brasil", fontweight="bold", color=VERDE)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "01_area_protegida_regiao.png"), dpi=150, bbox_inches="tight")
plt.show()

# ── 2. Scatter: % Área Protegida × IDH ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
for regiao, grupo in base.groupby("REGIAO"):
    cor = CORES_REGIAO.get(regiao, "#78909C")
    ax.scatter(grupo["PERC_AREA_PROTEGIDA"], grupo["IDH"],
               color=cor, label=regiao, s=90, alpha=0.85, zorder=3)
    for _, row in grupo.iterrows():
        ax.annotate(row["UF"], (row["PERC_AREA_PROTEGIDA"], row["IDH"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
mask = base["IDH"].notna()
z    = np.polyfit(base.loc[mask,"PERC_AREA_PROTEGIDA"], base.loc[mask,"IDH"], 1)
xfit = np.linspace(base["PERC_AREA_PROTEGIDA"].min(), base["PERC_AREA_PROTEGIDA"].max(), 100)
ax.plot(xfit, np.poly1d(z)(xfit), color="#E53935", linestyle="--", alpha=0.7, label="Tendência")
r = get_rho("IDH Estadual")
ax.set_xlabel("% de Área Protegida por UCs")
ax.set_ylabel("IDH Estadual (2021)")
ax.set_title(f"% Área Protegida × IDH  |  ρ={r[1]:+.3f}  {r[3]}", fontweight="bold", color=VERDE)
ax.legend(loc="lower right", fontsize=8)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "02_scatter_area_idh.png"), dpi=150, bbox_inches="tight")
plt.show()

# ── 3. Scatter: % Área Protegida × Desmatamento ──────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
for regiao, grupo in base.groupby("REGIAO"):
    cor = CORES_REGIAO.get(regiao, "#78909C")
    ax.scatter(grupo["PERC_AREA_PROTEGIDA"], grupo["DESMATAMENTO"],
               color=cor, label=regiao, s=90, alpha=0.85, zorder=3)
    for _, row in grupo.iterrows():
        ax.annotate(row["UF"], (row["PERC_AREA_PROTEGIDA"], row["DESMATAMENTO"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
r = get_rho("Desmatamento")
ax.set_xlabel("% de Área Protegida por UCs")
ax.set_ylabel("Desmatamento 2023 (km²) – PRODES/INPE")
ax.set_title(f"% Área Protegida × Desmatamento  |  ρ={r[1]:+.3f}  {r[3]}", fontweight="bold", color=VERDE)
ax.legend(loc="upper right", fontsize=8)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "03_scatter_area_desmatamento.png"), dpi=150, bbox_inches="tight")
plt.show()

# ── 4. Scatter: % Área Protegida × PIB per capita ────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
for regiao, grupo in base.groupby("REGIAO"):
    cor = CORES_REGIAO.get(regiao, "#78909C")
    ax.scatter(grupo["PERC_AREA_PROTEGIDA"], grupo["PIB_PC"],
               color=cor, label=regiao, s=90, alpha=0.85, zorder=3)
    for _, row in grupo.iterrows():
        ax.annotate(row["UF"], (row["PERC_AREA_PROTEGIDA"], row["PIB_PC"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
mask = base["PIB_PC"].notna()
z    = np.polyfit(base.loc[mask,"PERC_AREA_PROTEGIDA"], base.loc[mask,"PIB_PC"], 1)
xfit = np.linspace(base["PERC_AREA_PROTEGIDA"].min(), base["PERC_AREA_PROTEGIDA"].max(), 100)
ax.plot(xfit, np.poly1d(z)(xfit), color="#E53935", linestyle="--", alpha=0.7, label="Tendência")
r = get_rho("PIB")
ax.set_xlabel("% de Área Protegida por UCs")
ax.set_ylabel("PIB per capita 2022 (R$)")
ax.set_title(f"% Área Protegida × PIB per capita  |  ρ={r[1]:+.3f}  {r[3]}", fontweight="bold", color=VERDE)
ax.legend(loc="upper right", fontsize=8)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "04_scatter_area_pib.png"), dpi=150, bbox_inches="tight")
plt.show()

# ── 5. Top 10 estados por % de área protegida ────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
top10 = (base.nlargest(10, "PERC_AREA_PROTEGIDA")
             [["UF","ESTADO","PERC_AREA_PROTEGIDA","REGIAO"]]
             .iloc[::-1])
cores_top = [CORES_REGIAO.get(r, "#78909C") for r in top10["REGIAO"]]
bars = ax.barh(top10["ESTADO"], top10["PERC_AREA_PROTEGIDA"], color=cores_top)
for bar, val in zip(bars, top10["PERC_AREA_PROTEGIDA"]):
    ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height()/2,
            f"{val:.1f}%", va="center", fontweight="bold")
patches = [mpatches.Patch(color=cor, label=reg) for reg, cor in CORES_REGIAO.items()
           if reg in top10["REGIAO"].values]
ax.legend(handles=patches, loc="lower right", fontsize=8)
ax.set_title("Top 10 Estados por % de Área Protegida", fontweight="bold", color=VERDE)
ax.set_xlabel("% de Área Protegida")
ax.set_xlim(0, 115)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "05_top10_estados.png"), dpi=150, bbox_inches="tight")
plt.show()

# ── 6. Lift das regras de associação ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 6))
labels_r = [r[0] for r in resultados_regras]
lifts    = [r[3] for r in resultados_regras]
confs    = [r[2] * 100 for r in resultados_regras]
bars6 = ax.bar(range(len(labels_r)), lifts, color=VERDE, alpha=0.8)
ax.set_xticks(range(len(labels_r)))
ax.set_xticklabels(labels_r, rotation=18, ha="right", fontsize=9)
ax.axhline(1, color="gray", linestyle="--", label="Lift = 1 (acaso)")
for bar, lift, conf in zip(bars6, lifts, confs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
            f"Lift={lift:.2f}\nConf={conf:.0f}%", ha="center", fontsize=8, fontweight="bold")
ax.set_ylabel("Lift")
ax.set_title("Lift das Regras de Associação – Brasil (27 UFs)", fontweight="bold", color=VERDE)
ax.legend()
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "06_lift_regras.png"), dpi=150, bbox_inches="tight")
plt.show()

# ── 7. Heatmap de correlações de Spearman ────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
cols_corr   = ["PERC_AREA_PROTEGIDA","IDH","PIB_PC","DESMATAMENTO","QTD_UCS"]
labels_heat = ["% Área Prot.", "IDH", "PIB pc", "Desmat.", "Nº UCs"]
corr_matrix = base[cols_corr].dropna().corr(method="spearman")
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
            center=0, linewidths=0.5, square=True, ax=ax,
            xticklabels=labels_heat, yticklabels=labels_heat)
ax.set_title("Correlações de Spearman – Estados Brasileiros", fontweight="bold", color=VERDE)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "07_heatmap_correlacoes.png"), dpi=150, bbox_inches="tight")
plt.show()

# ── 8. Clusters: IDH × % Área Protegida ──────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
for c in sorted(base["CLUSTER"].unique()):
    grupo = base[base["CLUSTER"] == c]
    cor   = CORES_CLUSTER.get(c, "#78909C")
    ax.scatter(grupo["PERC_AREA_PROTEGIDA"], grupo["IDH"],
               color=cor, label=f"Cluster {c} (n={len(grupo)})", s=100, alpha=0.85, zorder=3)
    for _, row in grupo.iterrows():
        ax.annotate(row["UF"], (row["PERC_AREA_PROTEGIDA"], row["IDH"]),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("% de Área Protegida por UCs")
ax.set_ylabel("IDH Estadual (2021)")
ax.set_title("Clusters K-Means – IDH × % Área Protegida por Estado",
             fontweight="bold", color=VERDE)
ax.legend(fontsize=9)
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "08_clusters_idh_area.png"), dpi=150, bbox_inches="tight")
plt.show()

print("\nGráficos salvos na pasta do script.")
print("\n" + "=" * 60)
print("ANÁLISE KDD CONCLUÍDA – ESCALA NACIONAL (Brasil, 27 UFs)")
print("=" * 60)
