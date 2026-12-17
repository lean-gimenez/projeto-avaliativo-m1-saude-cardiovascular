##########################################################################
# LIMPEZA E TRATAMENTO DE DADOS
# VALIDAÇÃO, PADRONIZAÇÃO E TRANSFORMAÇÕES DOS DADOS
##########################################################################

import numpy as np
import pandas as pd

## NULOS
### Serão imputados como NaN durante o split

class Limpeza():
    def __init__(self, dados):
        """Inicializa a classe."""
        self.dados = dados.copy()
        self.registro = []

    def registrar(self, passo, antes, depois):
        """ Registra cada passo que modifica o df."""
        self.registro.append({'passo': passo, 'antes': antes, 'depois': depois})

    def relatorio(self):
        """Retorna um resumo textual das transformações e remoções aplicadas."""
        print("\n", "=" * 30, "RELATÓRIO", "=" * 30)
        return pd.DataFrame(self.registro)

class TratadorDados(Limpeza):
    """Realiza o tratamento e a limpeza pré-split do DataFrame de indicadores cardiovasculares."""

    ## DUPLICADOS
    ### Remoção de duplicados exatos
    def remover_duplicados(self):
        """Remove registros duplicados exatos mantendo a primeira ocorrência."""
        antes = len(self.dados)
        self.dados = self.dados.drop_duplicates(keep='first')
        self.registrar("Remoção de duplicados exatos", antes, len(self.dados))
        return self

    ## VALORES FORA DO DOMINIO
    ### BMI: manter os dados clinicamente plausíveis (12-98).
    ### Age: 99 é utilizado como Não resposta, ou seja, será tratado como NaN.
    ### HighBP: so pode conter valor 0 e 1. Valor 9 será trocado por NaN.

    def conversao_fora_dominio_para_nan(self):
        """Converte valores fora do domínio clínico válido em NaN para posterior imputação."""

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
        """Remove colunas identificadoras sem valor preditivo (como id_registro_didatico)."""

        antes = f"{self.dados.shape[1]} col" # Quantidade de colunas
        if 'id_registro_didatico' in self.dados.columns:
            self.dados = self.dados.drop(columns=['id_registro_didatico'])
        self.registrar("Remoção de coluna 'id_registro_didatico'", antes, f"{self.dados.shape[1]} col")
        
        return self

    
    ## VALIDAR DADOS    
    def validar_dados(self, df=None):
        """Verifica se todas as colunas estão dentro dos domínios esperados após a limpeza."""

        if df is None:
            df = self.dados

        dominios = {
            'HeartDiseaseorAttack': [0,1],
            'HighBP': [0,1],
            'HighChol': [0,1],
            'CholCheck': [0,1],
            'BMI': (12,98), # tupla (limites min max)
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
        antes_cols = f"{df_out.shape[1]} col" # Quant de colunas antes de criar a nova
        df_out["TotalDiasSaudeRuim"] = df_out["MentHlth"] + df_out["PhysHlth"]
        self.registrar("Coluna derivada TotalDiasSaudeRuim", antes_cols, f"{df_out.shape[1]} col")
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
            f"Trocar tipos ({nome_df})", 
            antes_tipos,
            f"float: {(df_out.dtypes == 'float64').sum()}, int: {(df_out.dtypes == 'int64').sum()}"
            )

        return df_out