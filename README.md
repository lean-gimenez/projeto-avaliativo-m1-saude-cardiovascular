# PROJETO AVALIATIVO M1 SAUDE CARDIOVASCULAR 
* Nome do projeto no GitHub: `projeto-avaliativo-m1-saudecardiovascular`
* Link ao repo no github: 
* Descrição: Pipeline em Python (POO) para leitura, inspeção, limpeza, validação, divisão treino/teste, treinamento de um modelo preditivo supervisionado e avaliação dos resultados sobre a saúde cardiovascular de pacientes. Documentação de decisões.


# Dataset
Dataset_indicadores_cardiovasculares.csv
Pesquisa telefônica BRFSS 2015, Estados Unidos.
O dataframe contem 254880 filas e 23 colunas.


# 0. OBJETIVO DO PROJETO

* Identificar a variável `HeartDiseaseorAttack` como alvo (valor 0 = ausência de risco de doença cardíaca, valor 1 = relato de doença coronariana ou infarto).
* Treinar um modelo para classificar pacientes com e sem risco de sofrer uma doença cardíaca segundo os dados preenchidos por eles.


# 1. INSPEÇÃO

## 1.1 NULOS
### Quantidade de nulos por coluna (>0)
BMI         5025
MentHlth     804
PhysHlth    2209
### Valores nas colunas com nulos
           BMI  MentHlth  PhysHlth
nunique  126.0      31.0      31.0
min       -5.0       0.0       0.0
max      160.0      30.0      30.0
### Decisões sobre os nulos
Deixar eles como NaN para depois imputa-los no split.
Valores BMI costumam estar entre 12 e 92. Mudar valores fora desse rango para NaN antes do split.
Fonte para determinar os valores min-max do BMI (12-98): https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset (coluna BMI)


## 1.2 DUPLICADOS
O df contem 1200 dados repetidos. É preciso eliminar os duplicados (conservar só um desses registros).
### Decisões sobre os dupicados
Eliminar os registros exatamente iguais (= 1200 registros) com drop_duplicates(keep='first') antes do split.

## 1.3 GRÁFICOS INICIAIS e DECISÕES
Criação de tres gráficos:

* Barras para Heart Disease or Attack (Variável Alvo)
    Valores dentro do domínio indicado pelas anotações (0 e 1), porem quantidade de 0 é extremamente maior do que 1. 
    ### Decisão
    Ter isso em conta ao fazer o split treino/teste para manter a proporção.

* Boxplot para BMI
    Tem muitos outliers que serão transformados a NaN para não perder os valores das outras colunas.
    Valores min e max dos bigodes: 14 e 41.
    ### Decisão
    Optou-se por manter os dados clinicamente plausíveis (12-98), porém alguns deles sejam outliers.

* Barras para Age
    Segundo as anotações, a coluna Age tem valores de 1 a 13 (faixas etarias). 
    Como o df tem valores de 1 a 13 mais um valor 99 (14 colunas).
    ### Decisão
    99 é utilizado como Não resposta, ou seja, será tratado como NaN.

## 1.4 OUTROS VALORES ERRADOS

### HighBP
0.0    145139
1.0    109089
9.0       652
* So pode conter valor 0 e 1. Valor 9 será trocado por NaN.

## 1.5 Tipos de dados
Todos os dados float, deveriam ser int. Serão modificados no split.


# 2. LIMPEZA e PADRONIZAÇÃO

## Relatório de limpeza
                                      passo   antes  depois
0              Remoção de duplicados exatos  254880  253680
1              BMI fora de [12, 98] --> NaN    5000    5700
2               Age fora de [1, 13] --> NaN       0     400
3             HighBP fora de [0, 1] --> NaN       0     650
4  Remoção de coluna 'id_registro_didatico'      23      22
5                   Validação de categorias       0       0

## 2.1 DUPLICADOS
De 254880 dados, foram removidos 1200, ficando apenas 253680.

## 2.2 CONVERSÃO PARA NaN
Os dados fora do dominio de algumas colunas foram trocados por NaN.
Domínio de BMI = [12, 98] - 700 dados foram trocados por NaN (de 5000 NaN para 5700 NaN)
Domínio de Age = [1, 13] - 400 dados foram trocados por NaN (de 0 NaN para 400 NaN)
Domínio de HighBP = [0, 1] - 650 dados foram trocados por NaN (de 0 NaN para 650 NaN)

## 2.3 EXCLUSÃO DA COLUNA id_registro_didatico
For eliminada por não conter informação relevante para a predição.
Então tem uma coluna menos: de 23 a 22.

## 2.4 VALIDAÇÃO
Os tipos de dados foram validados dentro dos domínios de cada coluna indicados pelas Anotações.
Antes do split, todos os dados estão certos.


# 3. TREINO-TESTE

## 3.1 DIVISÃO DO DF
O df foi dividido em *X* (= treino) e *y* (= teste).


## 3.X ESCALAR/PADRONIZAR
* Os dados foram escalados com StandardScaler para colunas de até 13 valores únicos.
* A coluna BMI foi padronizada com RobustScaler por conter outliers (StandardScaler é muito sensível aos outliers e poderia estragar as métricas e predição).
* As colunas binarias não foram padronizadas por já conter valores 0 e 1.


# BRANCHES
* main
* * develop
* * * leitura-inspecao-de-dados
* * * analise-exploratoria-graficos