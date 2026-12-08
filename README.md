# projeto-avaliativo-m1-saudecardiovascular
Pipeline em Python (POO) para leitura, inspeção, limpeza, validação e divisão (treino/teste) de dados de saúde cardiovascular, e documentação de decisões.

# Dataset
Dataset_indicadores_cardiovasculares.csv
Pesquisa telefônica BRFSS 2015, Estados Unidos.
O dataframe contem 254880 filas e 23 colunas.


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


# BRANCHES
* main
* * develop
* * * leitura-inspecao-de-dados
* * * analise-exploratoria-graficos