import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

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


def graficos_eda():
    sns.set_theme(style='whitegrid')
    sns.set_palette('viridis')

    fig, ax = plt.subplots(1,3, figsize=(12,4))

    # HeartDiseaseorAttack: Barras
    count_heart_disease_attack = df_original['HeartDiseaseorAttack'].value_counts().reset_index()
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
        data=df_original,
        y='BMI',
        ax=ax[1]
    )
    ax[1].set_title('Distribuição de BMI')
    ax[1].set_ylabel('BMI (kg/m²)')

    # Age: Barras
    count_idade = df_original['Age'].value_counts().sort_index().reset_index()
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
df_original = ler_dataset(dataset)
inspecao_inicial(df_original)
graficos_eda()
##########################################################################

# LIMPEZA E TRATAMENTO DE DADOS

## NULOS
### Serão imputados como NaN durante o split

## DUPLICADOS


# class Limpeza():
#     def __init__(self, dados):
#         self.dados = dados.copy()
#         self.registro = []

#     def registrar(self, passo, antes, depois):
#         self.registro.append({'passo': passo, 'antes': antes, 'depois': depois})

#     def relatorio(self):
#         return pd.DataFrame(self.registro)

# limpeza = Limpeza()

# class TratadorAusentes(Limpeza):
    
#     def converter_tokens(self, tokens):
#         antes = int(self.dados.isna().sum().sum())
#         self.dados = self.dados.replace(self.tokens, np.nan)
#         self.registrar(f"Dados {tokens} --> NaN", antes, int(self.dados.isna().sum().sum()))

# limpeza = TratadorAusentes(limpeza.dados)