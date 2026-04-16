# KDD – Unidades de Conservação de Santa Catarina (IA II)

Este projeto aplica o processo de **KDD (Knowledge Discovery in Databases)** e técnicas de **Inteligência Artificial** para analisar a distribuição e a eficácia das Unidades de Conservação (UCs) nos municípios de Santa Catarina. O estudo foi desenvolvido para a disciplina de Inteligência Artificial II na UNIVALI.

## 📌 Visão Geral
O objetivo principal é identificar padrões de preservação ambiental através da integração de bases de dados geográficas e administrativas, utilizando algoritmos de agrupamento e associação para compreender como o estado protege o seu território.

## 🛠️ Tecnologias Utilizadas
* **Linguagem:** Python 3.x
* **Manipulação de Dados:** `Pandas`, `Numpy`
* **Geoprocessamento:** `GeoPandas` (Shapefiles IBGE)
* **Inteligência Artificial:** `Scikit-Learn` (K-Means, StandardScaler)
* **Estatística:** `SciPy` (Spearman, Qui-Quadrado)
* **Visualização:** `Matplotlib`, `Seaborn`

## 🚀 Etapas do Processo de KDD

### 1. Seleção e Integração
Consolidação de múltiplas bases de dados:
* Planilhas de UCs Federais, Estaduais e Municipais (2024).
* Malha Municipal de Santa Catarina (IBGE 2025).

### 2. Pré-processamento e Limpeza
* **Normalização:** Tratamento de nomes de municípios e remoção de inconsistências.
* **Imputação:** Tratamento de valores ausentes (áreas de UCs) através da mediana por esfera administrativa.
* **Engenharia de Atributos:** Criação de métricas como `% de Área Protegida` por município.

### 3. Mineração de Dados (Data Mining)
* **Clustering (K-Means):** Agrupamento de municípios em perfis distintos (Baixa proteção, Alta concentração e Megaáreas). A validação foi realizada via *Silhouette Score*.
* **Regras de Associação:** Identificação de dependências entre a esfera administrativa (Federal/Estadual/Municipal) e o nível de proteção do município através de métricas de *Lift* e *Confiança*.
* **Análise Estatística:** Correlação de Spearman para validar a relação entre o número de UCs e a área efetivamente preservada.

### 4. Visualização dos Resultados
O sistema gera automaticamente análises gráficas detalhadas, incluindo:
* Distribuição de UCs por esfera.
* Evolução histórica de criação de áreas protegidas por década.
* Mapas de calor e dispersão de clusters.
* Ranking dos municípios com maior cobertura vegetal protegida.

## 📊 Principais Descobertas
* Identificação de uma associação estatisticamente significativa entre a presença de UCs Federais e o alto percentual de área protegida municipal.
* Validação de que a criação de unidades municipais tem sido o motor de crescimento da preservação na última década.

## 👥 Integrantes
* Henrique Cipriani
* Henrique Reis
* Julia Beatriz Adão
* Vinícius Marques Kunz
* Eduardo Mateus Ferreira
* Marco Antonio Martins Akerman

## ⚖️ Licença
Este projeto foi desenvolvido para fins académicos.
