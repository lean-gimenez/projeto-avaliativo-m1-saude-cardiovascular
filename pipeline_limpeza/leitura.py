###########################################################################
# LEITURA E INSPEÇÃO DE DADOS
###########################################################################

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

class LeituraInspecao:
    """Responsável pela leitura, inspeção inicial e análise exploratória visual do dataset."""
    
    def __init__(self, caminho_dataset):
        """Inicializa a classe com o caminho do arquivo CSV bruto."""
        self.caminho_dataset = caminho_dataset
        self.df = None

    # DATASET: LEITURA
    def ler_dataset(self):
        """
        Lê o dataset e transforma ele em df
        """
        self.df = pd.read_csv(self.caminho_dataset)
        print(f"Dataset {self.caminho_dataset} carregado exitosamente.")
        return self.df

    # INSPECAO DE DADOS
    def inspecao_inicial(self):
        """
        Determina shape, colunas e info do df.
        Inspeciona nulos e duplicados.
        Inspeciona tipos de dados para fundamentar decisoes.
        """
        print("\n", "=" * 30, "INSPEÇÂO INICIAL", "=" * 30)
        print(f"\nO dataframe contem {self.df.shape[0]} filas e {self.df.shape[1]} colunas.")
        print("\n--- COLUNAS ---")
        print(self.df.columns.to_list())

        print("\n--- TIPOS DE DADOS ---")
        self.df.info()

        # NULOS
        print("\n--- NULOS ---")
        print("Quantidade de nulos por coluna (>0)")
        nulos = self.df.isna().sum()
        print(nulos[nulos > 0])

        df_nulos = self.df[nulos[nulos > 0].index.to_list()].agg(['nunique','min','max'])
        print(f"\nAs colunas {nulos[nulos > 0].index.to_list()} possuem dados nulos\n{df_nulos}")
        ## ['BMI', 'MentHlth', 'PhysHlth'] tem valores nulos

        ## Coluna BMI contem valores negativos/menores de 12 e maiores do que 98: 
        ## transformar a NaN por ser invalidos, 
        ## mas nao apagar para nao perder dados das outras colunas, pode ser erro de tipeo
        

        # DUPLICADOS
        print("\n--- DUPLICADOS ---")
        duplicados_totais = self.df.duplicated().sum() # mesmo id, mesmas respostas
        duplicados_id = self.df['id_registro_didatico'].duplicated().sum() # Dados duplicados segundo o id_registro_didatico
        duplicados_conflito = duplicados_id - duplicados_totais 
        duplicados_sem_id = self.df.drop(columns=['id_registro_didatico']).duplicated().sum()
        mesmas_respostas_id_diferente = duplicados_sem_id - duplicados_totais

        print(f"Duplicados totais (mesmo id, mesmas respostas): {duplicados_totais}")
        print(f"Conflitos de ID (mesmo id, diferentes respostas): {duplicados_conflito}")
        print(f"Pessoas distintas com respostas idênticas (diferente id, mesmas respostas): {mesmas_respostas_id_diferente}")

        if duplicados_conflito == 0 and mesmas_respostas_id_diferente == 0:
            print(f"OS dados contem {duplicados_totais} cópias exatas que precisam ser removidas.")
        elif duplicados_conflito > 0:
            print(f"Existem {duplicados_conflito} registros com mesmo ID e respostas diferentes")
        else:
            print(f"O df contem {duplicados_totais} cópias exatas e {mesmas_respostas_id_diferente} registros com respostas iguais mas IDs distintos.")

        # VALORES DE TODAS AS COLUNAS (revisar que os nulos sejam validos)

        print("\n--- Valores de cada coluna ---".upper())
        for col in self.df.columns:
            print(f"\n--- {col} (dtype: {self.df[col].dtype}) ---")
            contagem = self.df[col].value_counts(dropna=False).sort_index().head(15)
            print(contagem.to_string(header=False))
            if self.df[col].nunique() > 15:
                print("Extremos superiores:", self.df[col].value_counts().sort_index().tail(3).to_dict())

        print("\n--- Amostra do df ---".upper())
        print(f"{self.df.sample(5)}")


    ###########################################################################
    # GRÁFICOS EDA
    ###########################################################################

    # GUARDAR GRÁFICOS
    def guardar_mostrar_grafico(self, fig, nome_grafico):
        """Salva a figura gerada em 'saidas/graficos/' e fecha o objeto matplotlib."""
        pasta = 'saidas/graficos/'
        os.makedirs(pasta, exist_ok=True)
        fig.savefig(os.path.join(pasta, nome_grafico), dpi=300, bbox_inches='tight')
        plt.close(fig)


    def graficos_eda(self):
        """Gera e salva os gráficos exploratórios iniciais (HeartDiseaseorAttack, BMI e Age)."""
        sns.set_theme(style='whitegrid')
        sns.set_palette('viridis')

        fig, ax = plt.subplots(1,3, figsize=(12,4))

        # HeartDiseaseorAttack: Barras
        count_heart_disease_attack = self.df['HeartDiseaseorAttack'].value_counts().reset_index()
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
            data=self.df,
            y='BMI',
            ax=ax[1]
        )
        ax[1].set_title('Distribuição de BMI')
        ax[1].set_ylabel('BMI (kg/m²)')

        # Age: Barras
        count_idade = self.df['Age'].value_counts().sort_index().reset_index()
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
        
        self.guardar_mostrar_grafico(fig, 'graficos_eda.png')