## **README.md para o projeto**

```markdown
# 🎓 ISCIM - Sistema de Previsão de Desempenho Académico

Sistema baseado em Inteligência Artificial para prever o desempenho académico de estudantes, desenvolvido para o **Instituto Superior de Comunicação e Imagem de Moçambique (ISCIM)**.

## 📋 Índice

- [Sobre o Projeto](#sobre-o-projeto)
- [Funcionalidades](#funcionalidades)
- [Tecnologias Utilizadas](#tecnologias-utilizadas)
- [Pré-requisitos](#pré-requisitos)
- [Instalação](#instalação)
- [Como Usar](#como-usar)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Modelo de Machine Learning](#modelo-de-machine-learning)
- [Resultados](#resultados)
- [Contribuição](#contribuição)
- [Licença](#licença)
- [Contato](#contato)

## 📌 Sobre o Projeto

Este projeto tem como objetivo auxiliar a comunidade académica do ISCIM na identificação precoce de estudantes com potencial risco de reprovação, permitindo intervenções pedagógicas direcionadas.

O sistema utiliza um modelo de **Random Forest** treinado com dados reais de estudantes, considerando fatores como:
- Perfil pessoal (idade, género)
- Histórico académico (reprovações anteriores, faltas)
- Hábitos de estudo (horas semanais)
- Contexto familiar (educação dos pais, apoio familiar)
- Recursos disponíveis (acesso à internet, atividades extracurriculares)

## ✨ Funcionalidades

- ✅ **Interface intuitiva** desenvolvida com Streamlit
- ✅ **Previsão em tempo real** da probabilidade de aprovação
- ✅ **Análise detalhada** do perfil do estudante
- ✅ **Métricas visuais** com indicadores de desempenho
- ✅ **Dashboard responsivo** com design elegante
- ✅ **Exportação de resultados** (planejado)

## 🛠️ Tecnologias Utilizadas

| Tecnologia | Versão | Finalidade |
|------------|--------|-------------|
| Python | 3.11+ | Linguagem principal |
| Streamlit | 1.28.1 | Interface web |
| Scikit-learn | 1.3.0 | Modelo Random Forest |
| Pandas | 2.0.3 | Manipulação de dados |
| NumPy | 1.24.3 | Computação numérica |
| Joblib | 1.3.2 | Persistência do modelo |
| Matplotlib | 3.7.2 | Visualização de dados |
| Seaborn | 0.12.2 | Visualização estatística |

## 📋 Pré-requisitos

Antes de começar, certifique-se de ter instalado:

- **Python 3.11 ou superior**
- **Pip** (gerenciador de pacotes Python)
- **Git** (opcional, para clonar o repositório)



### 2. Instale as dependências

```bash
pip install -r requirements.txt
```

### 3. Prepare o dataset

O dataset `student-mat.csv` deve estar na raiz do projeto. Se não tiver, execute:

```bash
python baixar_dataset.py
```

### 4. Treine o modelo

```bash
python treinar_rf.py
```

### 5. Execute a aplicação

```bash
streamlit run app_rf.py
```

A aplicação estará disponível em `http://localhost:8501`

## 📖 Como Usar

### Passo 1: Preencha os dados do estudante

Preencha todos os campos do formulário com as informações do estudante:

#### Perfil Pessoal
- **Idade**: 15 a 35 anos
- **Género**: Masculino ou Feminino

#### Histórico Académico
- **Horas de estudo semanais**: 
  - 1: < 2 horas
  - 2: 2-5 horas
  - 3: 5-10 horas
  - 4: > 10 horas
- **Reprovações anteriores**: 0 a 4 disciplinas
- **Faltas no semestre**: 0 a 50 faltas

#### Contexto Familiar
- **Educação da mãe/pai**: Nenhum, Primário, Secundário, Superior, Pós-graduação
- **Internet em casa**: Sim ou Não
- **Apoio familiar**: Sim ou Não
- **Atividades extracurriculares**: Sim ou Não

### Passo 2: Analise o desempenho

Clique no botão **"🔍 ANALISAR DESEMPENHO"** para gerar a previsão.

### Passo 3: Interprete os resultados

O sistema retornará:

- **Status da previsão**: Aprovado ou Risco de Reprovação
- **Probabilidade**: Percentual de chance de aprovação
- **Perfil académico**: Classificação do perfil (Excelente, Moderado ou Atenção)
- **Métricas detalhadas**:
  - Dedicação ao estudo
  - Histórico académico
  - Assiduidade


## 🤖 Modelo de Machine Learning

### Algoritmo: Random Forest

O modelo utiliza **Random Forest Classifier** com os seguintes parâmetros otimizados via Grid Search:

```python
best_params = {
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 5,
    'min_samples_leaf': 2
}
```

### Processamento dos Dados

1. **One-Hot Encoding**: Conversão de variáveis categóricas
2. **Balanceamento**: Upsampling da classe minoritária
3. **Normalização**: StandardScaler para padronização
4. **Validação**: Cross-validation (5 folds)

### Features Utilizadas

O modelo considera 45 features após o one-hot encoding, incluindo:

- `age` - Idade
- `studytime` - Horas de estudo
- `failures` - Reprovações
- `absences` - Faltas
- `Medu`, `Fedu` - Educação dos pais
- `sex_M`, `sex_F` - Género
- `internet_yes/no` - Acesso à internet
- `famsup_yes/no` - Apoio familiar
- `activities_yes/no` - Atividades extracurriculares

## 📊 Resultados

### Métricas de Desempenho

| Métrica | Valor |
|---------|-------|
| Acurácia | ~78% |
| AUC-ROC | ~0.83 |
| Precisão (Aprovado) | ~0.82 |
| Recall (Aprovado) | ~0.78 |

### Matriz de Confusão Típica

```
                 Previsto
              Reprovado  Aprovado
Real Reprovado    26        7
     Aprovado     10       36
```





