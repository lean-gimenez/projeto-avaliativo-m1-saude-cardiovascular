import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler

# LEITURA E INSPEÇÃO DE DADOS

# Dataset: leitura
dataset = "Dataset_indicadores_cardiovasculares.csv"

def ler_dataset(dataset):
    df_original = pd.read_csv(dataset)
    print(f"Dataset {dataset} carregado exitosamente.")
    return df_original

# INSPECAO DE DADOS
def inspecao_inicial(df):
    """
    Determina shape, colunas e info do df.
    Inspeciona nulos e duplicados.
    Inspeciona tipos de dados para fundamentar decisoes.
    """
    print("\n", "=" * 30, "INSPEÇÂO INICIAL", "=" * 30)
    print(f"\nO dataframe contem {df.shape[0]} filas e {df.shape[1]} colunas.")
    print("\n--- COLUNAS ---")
    print(df.columns.to_list())

    print("\n--- TIPOS DE DADOS ---")
    print(df.info())

    # NULOS
    
    print("\n--- NULOS ---")
    print("Quantidade de nulos por coluna (>0)")
    nulos = df.isna().sum()
    print(nulos[nulos > 0])

    df_nulos = df[nulos[nulos > 0].index.to_list()].agg(['nunique','min','max'])
    print(f"\nAs colunas {nulos[nulos > 0].index.to_list()} possuem dados nulos\n{df_nulos}")
    ## ['BMI', 'MentHlth', 'PhysHlth'] tem valores nulos

    ## Coluna BMI contem valores negativos/menores de 12 e maiores do que 98: 
    ## transformar a NaN por ser invalidos, 
    ## mas nao apagar para nao perder dados das outras colunas, pode ser erro de tipeo
    

    # DUPLICADOS
    print("\n--- DUPLICADOS ---")
    duplicados_totais = df.duplicated().sum()
    duplicados_id = df['id_registro_didatico'].duplicated().sum() # Dados duplicados segundo o id_registro_didatico
    duplicados_conflito = duplicados_totais - duplicados_id
    # print(f"Duplicados totais (mesmo id, mesmas respostas): {duplicados_totais}")
    # print(f"Duplicados segundo o id (mesmo id): {duplicados_id}")
    # print(f"Duplicados em conflito (mesmo id, diferentes respostas): {duplicados_conflito}")
    if duplicados_conflito == 0:
        print(f"OS dados contem {duplicados_totais} duplicados totais que precisam ser removidos.")
    else:
        print(f"O df contem {duplicados_conflito} dados com mesmo ID e diferentes respostas.")

    print("\n--- Valores de cada coluna ---".upper())
    # VALORES DE TODAS AS COLUNAS (revisar que os nulos sejam validos)
    for col in df_original.columns:
        print(f"\n--- {col} (dtype: {df_original[col].dtype}) ---")
        print(df_original[col].value_counts(dropna=False).sort_index().head(15))
        if df_original[col].nunique() > 15:
            print("Extremos superiores:", df_original[col].value_counts().sort_index().tail(3).to_dict())

    print("\n--- Amostra do df ---".upper())
    print(f"{df.sample(5)}")


    # DUPLICADOS
    # O df contem 1200 dados duplicados
    # Verificar se os registros dupicados sao 100% identicos
    # duplicados_exatos = df.duplicated(keep=False).sum()
    # print(f"\nDados 100% duplicados: {duplicados_exatos}")

    # if duplicados_exatos / 2 == duplicados:
    #     print(f"O df contem {duplicados} dados repetidos. É preciso eliminar os duplicados (conservar só um desses registros).")


###########################################################################
# GRÁFICOS EDA
###########################################################################


# GUARDAR GRÁFICOS
def guardar_mostrar_grafico(fig, nome_grafico):
    pasta = 'saidas/graficos/'
    os.makedirs(pasta, exist_ok=True)
    plt.savefig(pasta + nome_grafico, dpi=300, bbox_inches='tight')
    plt.show()


def graficos_eda(df):
    sns.set_theme(style='whitegrid')
    sns.set_palette('viridis')

    fig, ax = plt.subplots(1,3, figsize=(12,4))

    # HeartDiseaseorAttack: Barras
    count_heart_disease_attack = df['HeartDiseaseorAttack'].value_counts().reset_index()
    count_heart_disease_attack.columns = ['HeartDiseaseorAttack', 'count']
    sns.barplot(
        data=count_heart_disease_attack,
        x='HeartDiseaseorAttack',
        y='count',
        hue='HeartDiseaseorAttack',
        legend=False,
        ax=ax[0]
        )
    ax[0].set_title("Heart Disease or Attack Count")
    for container in ax[0].containers:
        ax[0].bar_label(container, fmt='%d', padding=3, label_type='center', color='white')

    # BMI: Distribuicao
    sns.boxplot(
        data=df,
        y='BMI',
        ax=ax[1]
    )
    ax[1].set_title('Distribuição de BMI')
    ax[1].set_ylabel('BMI (kg/m²)')

    # Age: Barras
    count_idade = df['Age'].value_counts().sort_index().reset_index()
    count_idade.columns = ['Age', 'count']
    count_idade['Age'] = count_idade['Age'].astype(int).astype(str)
    sns.barplot(
        data=count_idade,
        x='Age',
        y='count',
        hue='Age',
        legend=False,
        ax=ax[2]
        )
    ax[2].set_title("Age Count")

    plt.tight_layout()
    
    guardar_mostrar_grafico(fig, 'graficos_eda')

# print(count_idade)


##########################################################################
# LIMPEZA E TRATAMENTO DE DADOS
# VALIDAÇÃO, PADRONIZAÇÃO E TRANSFORMAÇÕES DOS DADOS
##########################################################################


## NULOS
### Serão imputados como NaN durante o split

class Limpeza():
    def __init__(self, dados):
        self.dados = dados.copy()
        self.registro = []

    def registrar(self, passo, antes, depois):
        self.registro.append({'passo': passo, 'antes': antes, 'depois': depois})

    def relatorio(self):
        return pd.DataFrame(self.registro)

class TratadorDados(Limpeza):

    ## DUPLICADOS
    ### Remoção de duplicados exatos
    def remover_duplicados(self):
        antes = len(self.dados)
        self.dados = self.dados.drop_duplicates(keep='first')
        self.registrar("Remoção de duplicados exatos", antes, len(self.dados))
        return self

    ## VALORES FORA DO DOMINIO
    ### BMI: manter os dados clinicamente plausíveis (12-98).
    ### Age: 99 é utilizado como Não resposta, ou seja, será tratado como NaN.
    ### HighBP: so pode conter valor 0 e 1. Valor 9 será trocado por NaN.

    def conversao_fora_dominio_para_nan(self):
        # BMI fora de [12, 98] (-5, 160) -> np.nan
        antes_bmi = f"{int(self.dados['BMI'].isna().sum())} NaN" # Quantidade de NaN antes da conversao
        self.dados.loc[(self.dados['BMI'] < 12) | (self.dados['BMI'] > 98), 'BMI'] = np.nan # Localizar os dados que sejam menores a 12 ou maiores a 98 dentro da col 'BMI' e preencher NaN
        self.registrar("BMI fora de [12, 98] --> NaN", antes_bmi, f"{int(self.dados['BMI'].isna().sum())} NaN")

        # Age fora de [1, 13] (99) -> np.nan
        antes_age = f"{int(self.dados['Age'].isna().sum())} NaN" # Quantidade de NaN antes da conversao
        self.dados.loc[~self.dados['Age'].isin(range(1,14)), 'Age'] = np.nan # Localizar os dados que nao (~) estejam entre 1-14 dentro da col 'Age' e preencher NaN
        self.registrar("Age fora de [1, 13] --> NaN", antes_age, f"{int(self.dados['Age'].isna().sum())} NaN")

        # HighBP fora de [0, 1] (9) -> np.nan
        antes_hbp = f"{int(self.dados['HighBP'].isna().sum())} NaN"
        self.dados.loc[~self.dados['HighBP'].isin([0,1]), 'HighBP'] = np.nan
        self.registrar("HighBP fora de [0, 1] --> NaN", antes_hbp, f"{int(self.dados['HighBP'].isna().sum())} NaN")

        return self

    ## DECISAO SOBRE id_registro_didatico
    ### Será eliminado já que "é artificial e não identifica uma pessoa real" pode atrapalhar a predição
    def remover_coluna(self):
        antes = f"{self.dados.shape[1]} col" # Quantidade de colunas
        if 'id_registro_didatico' in self.dados.columns:
            self.dados = self.dados.drop(columns=['id_registro_didatico'])
        self.registrar("Remoção de coluna 'id_registro_didatico'", antes, f"{self.dados.shape[1]} col")
        
        return self

    
    ## VALIDAR DADOS    
    def validar_dados(self, df=None):
        if df is None:
            df = self.dados

        dominios = {
            'HeartDiseaseorAttack': [0,1],
            'HighBP': [0,1],
            'HighChol': [0,1],
            'CholCheck': [0,1],
            'BMI': (12,98), # tupla
            'Smoker': [0,1],
            'Stroke': [0,1],
            'Diabetes': [0,1,2],
            'PhysActivity': [0,1],
            'Fruits': [0,1],
            'Veggies': [0,1],
            'HvyAlcoholConsump': [0,1],
            'AnyHealthcare': [0,1],
            'NoDocbcCost': [0,1],
            'GenHlth': [1,2,3,4,5],
            'MentHlth': list(range(0,31)),
            'PhysHlth': list(range(0,31)),
            'DiffWalk': [0,1],
            'Sex': [0,1],
            'Age': list(range(1,14)),
            'Education': list(range(1,7)),
            'Income': list(range(1,9))
        }

        erros_totais = 0

        for col, validos in dominios.items():
            if col in df.columns:
                col_sem_nan = df[col].dropna() # remover NaN para medir os dados validos

                if isinstance(validos, tuple): # se o valor "validos" for uma tupla (no caso de BMI)
                    min_val, max_val = validos
                    invalidos = int(((col_sem_nan < min_val) | (col_sem_nan > max_val)).sum()) # é necessario indicar int()?
                else:
                    invalidos = int((~col_sem_nan.isin(validos)).sum()) # é necessario indicar int()?

                if invalidos > 0:
                    erros_totais += invalidos
                    print(f"A coluna {col} tem {invalidos} dados inválidos")
                    self.registrar(f"Validação falhou em {col}", f"{invalidos} inválidos", "0 inválidos")

        if erros_totais == 0:
            self.registrar(f"Validação de categorias", "0 inválidos", "0 inválidos")

        return self

    ## CRIAR COLUNA DERIVADA (executar post-split depois de imputar NaN)
    def coluna_derivada(self, df):
        df_out = df.copy()
        antes_cols = df_out.shape[1] # Quant de colunas antes de criar a nova
        df_out["TotalDiasSaudeRuim"] = df_out["MentHlth"] + df_out["PhysHlth"]
        self.registrar("Coluna derivada TotalDiasSaudeRuim", antes_cols, df_out.shape[1])
        return df_out

    ## TROCAR TIPOS PARA INT64 (executar post-split depois de imputar NaN)
    def trocar_int64(self, df, nome_df="df"):
        df_out = df.copy()
        antes_tipos = f"float: {(df_out.dtypes == 'float64').sum()}, int: {(df_out.dtypes == 'int64').sum()}"
        for col in df_out.columns:
            try:
                df_out[col] = df_out[col].astype("int64")
            except Exception as e:
                self.registrar(
                    f"Falha de conversão de tipo em '{col}': {e}", # mostrar erro (excepcao)
                    str(df_out[col].dtype), # tipo original
                    "Não convertido"
                    )
                
        self.registrar(
            f"Padronização de tipos ({nome_df})", 
            antes_tipos,
            f"float: {(df_out.dtypes == 'float64').sum()}, int: {(df_out.dtypes == 'int64').sum()}"
            )

        return df_out


##########################################################################
# DIVISÃO TREINO-TESTE
##########################################################################

class TreinoTeste:

    def __init__(self, tratador, alvo='HeartDiseaseorAttack', test_size=0.2, random_state=42):
        self.tratador = tratador
        self.alvo = alvo
        self.test_size = test_size
        self.random_state = random_state
        self.robust = RobustScaler() # Usado para BMI por conter outliers
        self.scaler = StandardScaler() # Usado para colunas não binarias

    # DIVIDIR DF EM TREINO E TESTE
    def split_df(self, df_pre_split):
        X = df_pre_split.drop(columns=[self.alvo])
        y = df_pre_split[self.alvo]

        # SPLIT 80/20 ESTRATIFICADO
        return train_test_split(X, y, test_size=self.test_size, random_state=self.random_state, stratify=y)

    # IMPUTAR NaN (SEGUNDO OS DADOS DE X_train)
    def imputar_nulos(self, X_train, X_test):
        """
        Imputa MEDIANA nas colunas numericas.
        Imputa MODA nas colunas categóricas.
        """

        X_train = X_train.copy()
        X_test = X_test.copy()

        len_antes = f"pre-split: {(X_train.isna().sum().sum())+(X_test.isna().sum().sum())}"

        numericas = ['BMI', 'MentHlth', 'PhysHlth']

        # Loop para extraer o valor para imputar e substituir os NaN
        for col in X_train.columns:
            # Obter valor (mediana ou moda)
            if col in numericas:
                valor = X_train[col].median() # Todas as medianas sao do tipo 'int'
            else:
                valor = X_train[col].mode()[0] # 0 porque pode conter mais de um elemento

            # Imputar valor obtido a cada coluna de X_train e X_test
            X_train[col] = X_train[col].fillna(valor)
            X_test[col] = X_test[col].fillna(valor)

        # Registrar
        self.tratador.registrar(
            "N° de NaN",
            len_antes,
            f"X_train: {X_train.isna().sum().sum()}, X_test: {X_test.isna().sum().sum()}"
        )
        
        return X_train, X_test


    # ESCALAR/PADRONIZAR
    def escalar(self, X_train, X_test):
        ## Renomear df X
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()

        # Colunas nao binarias sem BMI
        col_transform = []
        for col in X_train_scaled.drop(columns='BMI').columns:
            if X_train_scaled[col].nunique() != 2:
                col_transform.append(col)

        ## Aplicar RobustScaler
        X_train_scaled[['BMI']] = self.robust.fit_transform(X_train_scaled[['BMI']]) # Guardar valores de X_train e transformar
        X_test_scaled[['BMI']] = self.robust.transform(X_test_scaled[['BMI']]) # Transformar segundo os valores de X_train

        ## Aplicar StandardScaler
        X_train_scaled[col_transform] = self.scaler.fit_transform(X_train_scaled[col_transform])
        X_test_scaled[col_transform] = self.scaler.transform(X_test_scaled[col_transform])

        # Registrar


        return X_train_scaled, X_test_scaled


    def executar(self, df):
        # DIVIDIR
        X_train, X_test, y_train, y_test = self.split_df(df)

        ## LINHAS DE CADA CONJUNTO (X, y)
        print("\nVerificação das linhas de cada conjunto (X, y)".upper())
        print(f"X_train e y_train: {X_train.shape[0]} linhas")
        print(f"X_test e y_test: {X_test.shape[0]} linhas")

        ## ESTRATIFICACAO
        print(f"\nProporção de classes em train:\n{(y_train.value_counts(normalize=True)*100).round(2).astype(str) + ' %'}")
        print(f"\nProporção de classes em test:\n{(y_test.value_counts(normalize=True)*100).round(2).astype(str) + ' %'}")

        # IMPUTAR NULOS
        X_train, X_test = self.imputar_nulos(X_train, X_test)

        # TROCAR PARA INT
        X_train = self.tratador.trocar_int64(X_train, "X_train")
        X_test = self.tratador.trocar_int64(X_test, "X_test")

        # ESCALAR/PADRONIZAR
        X_train_scaled, X_test_scaled = self.escalar(X_train, X_test)

        return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test


#############################################################
# CaARREGAR DATASET COMO DF
df_original = ler_dataset(dataset)

# INSPEÇÃO INICIAL
inspecao_inicial(df_original)
graficos_eda(df_original)

# LIMPEZA E TRATAMENTO
tratador = TratadorDados(df_original)

# APLICAR TODOS OS METODOS DE LIMPEZA PRE-SPLIT
(
    tratador #
    .remover_duplicados() 
    .conversao_fora_dominio_para_nan()
    .remover_coluna()
    .validar_dados()
)

# EXTRAER self.dados DA CLASSE TratadorDados / GUARDAR EM df_pre_split
df_pre_split = tratador.dados 

# DIVISÃO TREINO/TESTE
treino_teste = TreinoTeste(tratador)
X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test = treino_teste.executar(df_pre_split)

print(tratador.relatorio()) # Funcao herdada da classe Limpeza
#############################################################





# Reconstruir df_train e df_test

# Aplicar transformacoes pendentes (coluna derivada e padronizar int64)

# Check final (nulos, duplicados e tipos)

# Exportar df como dataset (.csv) limpos

