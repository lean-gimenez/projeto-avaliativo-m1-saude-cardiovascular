import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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




df_original = ler_dataset(dataset)
inspecao_inicial(df_original)