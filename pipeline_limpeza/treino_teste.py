##########################################################################
# DIVISÃO TREINO-TESTE
##########################################################################

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler

class TreinoTeste:
    """Executa a divisão treino/teste estratificada e aplica imputação e escalonamento sem data leakage."""

    def __init__(self, tratador, alvo='HeartDiseaseorAttack', test_size=0.2, random_state=42):
        """Inicializa o divisor com a instância do tratador de dados."""
        self.tratador = tratador
        self.alvo = alvo
        self.test_size = test_size
        self.random_state = random_state
        self.robust = RobustScaler() # Usado para BMI por conter outliers
        self.scaler = StandardScaler() # Usado para colunas não binarias

    # DIVIDIR DF EM TREINO E TESTE
    def split_df(self, df_pre_split):
        """Separa features e target (80/20 estratificado), ajusta transformadores no treino e aplica no teste."""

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
        """
        Padroniza as variáveis numéricas ajustando o scaler apenas no treino e aplicando no teste.
        """
        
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

        return X_train_scaled, X_test_scaled


    def executar(self, df):
        """
        Separa features e target (80/20 estratificado), ajusta transformadores no treino e aplica no teste.
        """
        
        print("\n", "=" * 30, "DIVISÃO TREINO TESTE", "=" * 30)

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