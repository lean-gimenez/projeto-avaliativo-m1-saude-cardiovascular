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
    print("\nColunas")
    print(df.columns.to_list())
    print("\nTipos de dados no df:")
    print(df.info())
    print("\nQuantidade de nulos por coluna (>0)")
    nulos = df.isna().sum()
    print(nulos[nulos > 0])
    print("\nDados duplicados (coluna id_registro_didatico)")
    duplicados = df.duplicated('id_registro_didatico').sum() # Dados duplicados segundo o id_registro_didatico
    print(duplicados)
    print("\nAmostra do df")
    print(f"{df.sample(5)}")

    # NULOS
    ## ['BMI', 'MentHlth', 'PhysHlth'] tem valores nulos

    ## Valores unicos das colunas com valores nulos
    col_com_nulos = ['BMI', 'MentHlth', 'PhysHlth']

    dados_col_nulos = df[col_com_nulos].agg(['nunique','min','max'])
    print(dados_col_nulos)

    ## Coluna BMI contem valores negativos/menores de 12 e maiores do que 98: 
    ## transformar a NaN por ser invalidos, 
    ## mas nao apagar para nao perder dados das outras colunas, pode ser erro de tipeo

    # DUPLICADOS
    # O df contem 1200 dados duplicados
    # Verificar se os registros dupicados sao 100% identicos
    duplicados_exatos = df.duplicated(keep=False).sum()
    print(f"\nDados 100% duplicados: {duplicados_exatos}")

    if duplicados_exatos / 2 == duplicados:
        print(f"O df contem {duplicados} dados repetidos. É preciso eliminar os duplicados (conservar só um desses registros).")


###########################################################################
df_original = ler_dataset(dataset)
inspecao_inicial(df_original)
###########################################################################

# GRÁFICOS EDA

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
graficos_eda()
##########################################################################