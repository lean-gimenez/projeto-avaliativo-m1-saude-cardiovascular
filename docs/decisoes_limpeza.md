
projeto-avaliativo-m1-saude-cardiovascular

# 1. INSPEÇÃO INICIAL

## 1.1 NULOS

### Quantidade de nulos por coluna (>0)
```text
BMI         5025
MentHlth     804
PhysHlth    2209
```

### Valores nas colunas com nulos
```text
           BMI  MentHlth  PhysHlth
nunique  126.0      31.0      31.0
min       -5.0       0.0       0.0
max      160.0      30.0      30.0
```

### Decisões sobre os nulos
Deixar eles como NaN para depois imputá-los no split.
Valores BMI costumam estar entre 12 e 98. Mudar valores fora desse intervalo para NaN antes do split.
Fonte para determinar os valores min-max do BMI (12-98): https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset (coluna BMI)


## 1.2 DUPLICADOS

O df contém 1200 dados repetidos. É preciso eliminar os duplicados (conservar só um desses registros).

### Decisões sobre os duplicados
Eliminar os registros exatamente iguais (= 1200 registros) com drop_duplicates(keep='first') antes do split.

## 1.3 GRÁFICOS INICIAIS e DECISÕES

Criação de três gráficos:

* Barras para `HeartDiseaseorAttack` (variável alvo)
    Valores dentro do domínio indicado pelas anotações (`0` e `1`), porém quantidade de 0 é extremamente maior do que 1. 
    ### Decisão
    Ter isso em conta ao fazer o split treino/teste para manter a proporção.

* Boxplot para `BMI`
    Valores min e max dos bigodes: 14 e 41.
    ### Decisão
    Optou-se por manter os dados clinicamente plausíveis (`12-98`), ainda que alguns deles sejam outliers.

* Barras para `Age`
    Segundo as anotações, a coluna Age tem valores de `1 a 13` (faixas etárias). 
    Como o df tem valores de `1 a 13` mais um valor `99` (14 valores distintos).
    ### Decisão
    `99` é utilizado como *Não resposta*, ou seja, será tratado como `NaN`.

## 1.4 OUTROS VALORES ERRADOS

### HighBP
```text
0.0    145139
1.0    109089
9.0       652
```
* Só pode conter valor 0 e 1. Valor 9 será trocado por NaN.

## 1.5 Tipos de dados

Todos os dados float, deveriam ser int. Serão modificados no split.


# 2. LIMPEZA e PADRONIZAÇÃO

## Relatório de limpeza
```text
                                      passo   antes  depois
0              Remoção de duplicados exatos  254880  253680
1              BMI fora de [12, 98] --> NaN    5000    5700
2               Age fora de [1, 13] --> NaN       0     400
3             HighBP fora de [0, 1] --> NaN       0     650
4  Remoção de coluna 'id_registro_didatico'      23      22
5                   Validação de categorias       0       0
```

## 2.1 DUPLICADOS
De 254880 dados, foram removidos 1200, ficando apenas 253680.

## 2.2 CONVERSÃO PARA NaN
Os dados fora do domínio de algumas colunas foram trocados por NaN.
Domínio de BMI = [12, 98] - 700 dados foram trocados por NaN (de 5000 NaN para 5700 NaN)
Domínio de Age = [1, 13] - 400 dados foram trocados por NaN (de 0 NaN para 400 NaN)
Domínio de HighBP = [0, 1] - 650 dados foram trocados por NaN (de 0 NaN para 650 NaN)

(NOTA: Os valores iniciais aqui refletem o dataset já sem os 1.200 registros duplicados.)

## 2.3 EXCLUSÃO DA COLUNA id_registro_didatico
Foi eliminada por não conter informação relevante para a predição.
Então tem uma coluna menos: de 23 a 22.

## 2.4 VALIDAÇÃO
Os tipos de dados foram validados dentro dos domínios de cada coluna indicados pelas Anotações.
Antes do split, todos os dados estão certos.


# 3. TREINO-TESTE

## 3.1 DIVISÃO DO DF
O df foi dividido em *X_train*+*y_train* (= treino, 80% dos dados) e *X_test*+*y_test* (= teste, 20% dos dados).

## 3.2 ESTRATIFICAÇÃO
Foi aplicada uma divisão estratificada sobre a variável alvo `HeartDiseaseorAttack`
    `stratify=y`

## 3.3 IMPUTAÇÃO DE NULOS E CONVERSÃO DE TIPOS
* Colunas numéricas (`['BMI', 'MentHlth', 'PhysHlth']`)
    Foram imputadas com a Mediana (`.median()`)
* Colunas categóricas (as outras, sem o alvo)
    Foram imputadas com a Moda
    Como a Moda pode conter mais de um valor, foi escolhido o primeiro (`.mode()[0]`)
* Os tipos dos valores de todas as colunas foram trocados para int64 por conter valores int (terminados com '.0')

NOTA:
- As imputações foram aplicadas a X_train e X_test (sem y = categoria alvo)
- A *Mediana* e *Moda* foram calculadas apenas sobre X_train.

## 3.4 ESCALAR/PADRONIZAR

Ajustado apenas em *X_train* e aplicado a *X_test*:
- **StandardScaler:** aplicado às colunas não binárias (mais de 2 valores únicos), exceto `BMI`
    `Age`, `Education`, `Income`, `GenHlth`, `MentHlth`, `PhysHlth`
- **RobustScaler:** aplicado exclusivamente à coluna `BMI` por conter outliers (o `StandardScaler` é sensível a valores extremos e poderia distorcer a escala e a predição).
- **Colunas binárias:** não foram escalonadas por já conterem valores `0` e `1`.

