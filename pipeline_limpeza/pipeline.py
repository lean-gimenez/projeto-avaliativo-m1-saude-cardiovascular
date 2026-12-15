#############################################################
# PIPELINE COMPLETO
#############################################################

import pandas as pd
import os
import logging
from pipeline_limpeza.leitura import LeituraInspecao
from pipeline_limpeza.limpeza import TratadorDados
from pipeline_limpeza.treino_teste import TreinoTeste

class PipelineLimpeza:
    """
    Orquestra todas as etapas da pipeline de limpeza, logging e exportação dos datasets processados.
    """

    def __init__(self, caminho_dataset, pasta_saida="dados/processados", pasta_logs="logs"):
        """Inicializa a classe."""

        self.caminho_dataset = caminho_dataset
        self.pasta_saida = pasta_saida
        self.pasta_logs = pasta_logs
        self.logger = self.configurar_logger()

    def configurar_logger(self):
        """
        Configura e retorna o logger responsável por gravar a execução em 'logs/pipeline.log'.
        """

        os.makedirs(self.pasta_logs, exist_ok=True)
        caminho_log = os.path.join(self.pasta_logs, "pipeline.log")

        # Configurar logging
        logging.basicConfig(
            filename=caminho_log,
            filemode='w', # para sobrescrever com cada execução
            encoding="utf-8", # para poder ler todos os carateres
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s", # coloca timestamps
            datefmt="%d-%m-%Y %H:%M:%S" # formatea o timestamp
            )
        # Para nao mostrar as mensagens informativas de matplotlib
        logging.getLogger("matplotlib").setLevel(logging.WARNING)

        # Criar instancia Logger 
        self.logger = logging.getLogger("logger")

        return self.logger
        
    def executar(self):
        """
        Pipeline que executa todo
        """
        # Instanciar objeto LeituraInspecao
        leitor = LeituraInspecao(self.caminho_dataset)

        # 1. CARREGAR DATASET COMO DF
        df_original = leitor.ler_dataset()
        self.logger.info(f"Dataset carregado: {df_original.shape[0]} linhas e {df_original.shape[1]} colunas.")

        # 2. INSPEÇÃO INICIAL E GRÁFICOS
        leitor.inspecao_inicial()
        leitor.graficos_eda()
        self.logger.info("Inspeção inicial e gráficos EDA concluídos.")

        # 3. LIMPEZA E TRATAMENTO PRE-SPLIT
        tratador = TratadorDados(df_original)
        (
            tratador #
            .remover_duplicados() 
            .conversao_fora_dominio_para_nan()
            .remover_coluna()
            .validar_dados()
        )
        df_pre_split = tratador.dados
        self.logger.info(f"Limpeza pré-split concluída. Novo shape: {tratador.dados.shape}.")

        # 4. DIVISÃO TREINO/TESTE
        treino_teste = TreinoTeste(tratador)
        X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test = treino_teste.executar(df_pre_split)
        self.logger.info(f"Split 80/20 concluído: treino={X_train.shape[0]}, teste={X_test.shape[0]}.")
        print(tratador.relatorio()) # Funcao herdada da classe Limpeza

        # 5. RECONSTRUÇÂO E EXPORTAÇÃO DOS DF_TRAIN E DF_TEST
        df_train = pd.concat([X_train, y_train], axis=1)       
        df_test = pd.concat([X_test, y_test], axis=1)
        os.makedirs(self.pasta_saida, exist_ok=True)
        caminho_treino = os.path.join(self.pasta_saida, "treino_limpo.csv")
        caminho_teste = os.path.join(self.pasta_saida, "teste_limpo.csv")
        df_train.to_csv(caminho_treino, index=False)
        df_test.to_csv(caminho_teste, index=False)
        self.logger.info("Arquivos treino_limpo.csv e teste_limpo.csv salvos em dados/processados/.")

        self.logger.info("Pipeline finalizada com sucesso.")
        
        return df_train, df_test