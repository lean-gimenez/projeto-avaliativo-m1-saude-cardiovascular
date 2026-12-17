from pipeline_limpeza.pipeline import PipelineLimpeza

def main():
    """
    Execução principal do pipeline completo.
    """
    
    pipeline_limpeza = PipelineLimpeza(
        caminho_dataset = "dados/brutos/Dataset_indicadores_cardiovasculares.csv",
        pasta_saida = "dados/processados",
        pasta_logs = "logs"
    )

    pipeline_limpeza.executar()

if __name__ == "__main__":
    main()