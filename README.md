# projeto-avaliativo-m1-saudecardiovascular
Pipeline em Python (POO) para leitura, inspeção, limpeza, validação e divição (treino/teste) de dados de saúde cardiovascular, e documentação de decisões.

# Dataset


# Nulos
## Quantidade de nulos por coluna (>0)
BMI         5025
MentHlth     804
PhysHlth    2209
## Valores nas colunas com nulos
           BMI  MentHlth  PhysHlth
nunique  126.0      31.0      31.0
min       -5.0       0.0       0.0
max      160.0      30.0      30.0
## Decisões sobre os nulos
Deixar eles como NaN para depois imputa-los no split.
Valores BMI costumam estar entre 12 e 92. Mudar valores fora desse rango para NaN antes do split.
Fonte para determinar os valores min-max do BMI (12-92): https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset coluna BMI


# DUPLICADOS
O df contem 1200 dados repetidos. É preciso eliminar os duplicados (conservar só um desses registros).
## Decisões sobre os dupicados
Eliminar os registros exatamente iguais (= 1200 registros) com drop_duplicates(keep='first') antes do split.