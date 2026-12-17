# PROJETO AVALIATIVO M1 SAUDE CARDIOVASCULAR 

* Nome do projeto no GitHub: `projeto-avaliativo-m1-saude-cardiovascular`
* Link ao repo no github: 
* Descrição: Pipeline em Python (POO) para leitura, inspeção, limpeza, validação, divisão treino/teste sobre dados da saúde cardiovascular de pacientes. Documentação de decisões.


# 1. OBJETIVO DO PROJETO

* Identificar a variável `HeartDiseaseorAttack` como alvo (valor 0 = ausência de risco de doença cardíaca, valor 1 = relato de doença coronariana ou infarto).
* Construir um pipeline reprodutível com POO para inspeção, limpeza, divisão treino/teste e exportação dos datasets preparados para futuros modelos preditivos.

# 2. DATASET

* Dataset_indicadores_cardiovasculares.csv
* O dataframe contém 254880 linhas e 23 colunas.
* Pesquisa telefônica BRFSS 2015, Estados Unidos.
    A variável alvo do projeto é `HeartDiseaseorAttack`: 
        0 = ausência de histórico relatado e 1 = histórico autorrelatado de doença coronariana ou infarto.
    Ela deve ser identificada e preservada nas saídas, embora este projeto trate apenas da preparação dos dados e não exija modelo. Não representa parada cardíaca nem ocorrência futura; não deve ser usada para diagnóstico ou decisões clínicas.
    * Fonte original: https://www.cdc.gov/brfss/annual_data/annual_2015.html
    * Fonte do recorte: https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset
    * Cópia original: https://github.com/doguilmak/Heart-Diseaseor-Attack-Classification

## 2.1 COLUNAS E DESCRIÇÃO

`HeartDiseaseorAttack` : Histórico de doença coronariana ou infarto: 0 = não; 1 = sim.
`HighBP / HighChol`: Relato de pressão alta / colesterol alto: 0 = não; 1 = sim.
`CholCheck`: Verificação de colesterol nos últimos 5 anos: 0 = não; 1 = sim.
`BMI`: Índice de massa corporal informado no conjunto; valor numérico, não diagnóstico.
`Smoker / Stroke`: Relato de ter fumado ao menos 100 cigarros na vida / histórico de AVC: 0 = não; 1 = sim.
`Diabetes`: 0 = não; 1 = pré-diabetes; 2 = diabetes.
`PhysActivity / Fruits / Veggies`: Atividade física recente / consumo diário de frutas / consumo diário de vegetais: 0 = não; 1 = sim.
`HvyAlcoholConsump`: Indicador de consumo elevado de álcool, conforme definição do levantamento: 0 = não; 1 = sim.
`AnyHealthcare / NoDocbcCost`: Possui cobertura de saúde / não procurou médico por custo: 0 = não; 1 = sim.
`GenHlth`: Saúde geral autorreferida, categoria de 1 a 5; 1 indica excelente e 5, ruim.
`MentHlth / PhysHlth`: Número de dias com saúde mental / física não boa nos últimos 30 dias: 0 a 30.
`DiffWalk`: Dificuldade séria de caminhar ou subir escadas: 0 = não; 1 = sim.
`Sex`: Categoria codificada do levantamento: 0 = feminino; 1 = masculino; não descreve toda a diversidade de gênero.
`Age`: Faixa etária codificada de 1 a 13; não é idade em anos.
`Education / Income`: Escolaridade em categorias de 1 a 6 / renda domiciliar em categorias de 1 a 8; não são anos de estudo nem valores monetários diretos.
`id_registro_didatico`: Identificador artificial do registro, acrescentado exclusivamente para a atividade; não identifica uma pessoa real.


# 3. ESTRUTURA DE PASTAS

projeto-avaliativo-m1-pipeline-limpeza/
├── dados/
│   ├── brutos/
│       └── Dataset_indicadores_cardiovasculares.csv
│   └── processados/
│       ├── treino_limpo.csv
│       └── teste_limpo.csv
├── docs/
│   └── decisoes_limpeza.md
├── logs/
│   └── pipeline.log
├── pipeline_limpeza/
│   ├── leitura.py
│   ├── limpeza.py
│   ├── pipeline.py
│   └── treino_teste.py
├── saidas/
│   └── graficos
│       └── graficos_eda.png
├── .gitignore
├── requirements.txt
├── main.py
└── README.md


# 4. TECNOLOGIAS UTILIZADAS

* **Python**
* **Pandas** & **NumPy** —> manipulação, limpeza e validação tabular dos dados.
* **Scikit-learn** —> divisão estratificada treino/teste e padronização (`StandardScaler`, `RobustScaler`).
* **Matplotlib** & **Seaborn** —> visualização e análise exploratória inicial (EDA)
* **Logging** —> registro da execução da pipeline (`logs/pipeline.log`)


# 5. INSTRUÇÕES DE INSTALAÇÃO E EXECUÇÃO

1. Clonar o repositório e abrir a pasta do projeto no VS Code
        `git clone https://github.com/lean-gimenez/projeto-avaliativo-m1-saude-cardiovascular.git`
2. (Opcional) Criar e ativar ambiente virtual
        No terminal: `python -m venv .venv` e `.venv\Scripts\activate`
3. Instalar dependências
        No terminal: `pip install -r requirements.txt`
4. Executar `python main.py`


# 6. DECISÕES DE LIMPEZA

As decisões de limpeza estão documentadas em `docs/decisoes_limpeza.md`.


# 7. RESULTADOS ESPERADOS

## 7.1 SAÍDAS

* Datasets processados
    - `treino_limpo.csv`: 80% da base limpa
    - `teste_limpo.csv`: 20% da base limpa
* Gráficos explorarórios (`saidas/graficos/`)
    - `graficos_eda.png`: 
        - distribuição da variável-alvo (HeartDiseaseorAttack)
        - boxplot de BMI
        - distribuição por faixa etária (Age).
* Log de execução (`logs/pipeline.log`)
    14-12-2026 11:32:54 | INFO | Dataset carregado: 254880 linhas e 23 colunas.
    14-12-2026 11:32:57 | INFO | Inspeção inicial e gráficos EDA concluídos.
    14-12-2026 11:32:57 | INFO | Limpeza pré-split concluída. Novo shape: (253680, 22).
    14-12-2026 11:32:58 | INFO | Split 80/20 concluído: treino=202944, teste=50736.
    14-12-2026 11:33:00 | INFO | Arquivos treino_limpo.csv e teste_limpo.csv salvos em dados/processados/.
    14-12-2026 11:33:00 | INFO | Pipeline finalizada com sucesso.


# 8. BRANCHES

* main
* * develop
* * * leitura-inspecao-de-dados
* * * analise-exploratoria-graficos
* * * limpeza-tratamento-de-dados
* * * validacao-padronizacao-transformacao
* * * treino-teste
* * * estruturacao-pipeline-e-documentacao


# 9. RECONSTRUÇÃO DOS DF TREINO E TESTE

Para a reconstrução, utilizei os df não escalados.
    `df_train = X_train + y_train`
    `df_test = X_test + y_test`


# 10. LIMITAÇÕES E MELHORIAS FUTURAS




---

# 11. USO DE IA

Utilizei IA para esses contextos:

* Quando não entendia algum erro.
* Quando ficava perdido com as melhores práticas (forma de documentar, nomear variáveis e classes, modularizar).
* Conhecer o seguinte código para mostrar as labels nas colunas do gráfico de barras:
    `for container in ax[0].containers:`
        `ax[0].bar_label(container, fmt='%d', padding=3, label_type='center', color='white')`
* Traduzir para o português palavras específicas ou ver a ortografia (eu sou argentino).


# 12. VÍDEO
link