# 🧠 Perceptron do Zero em Python
Atividade prática desenvolvida por **Maria Clara** para a disciplina de Inteligência Artificial.

## 📌 Apresentação
Este trabalho tem como objetivo implementar um **Perceptron do zero**, sem uso de bibliotecas de Machine Learning, apenas com **Python** e **NumPy**.  
Foram explorados conceitos fundamentais de redes neurais artificiais, treinando e testando o modelo em **portas lógicas** (OR e AND), além de uma função de **maioria com 3 entradas**.

A atividade também propôs variações nos **hiperparâmetros**:
- Taxa de aprendizado (learning rate);
- Número de épocas (epochs);
- Funções de ativação (Sigmoid e Step/deg).

---

## ✅ Exercícios solicitados
- [x] **Varie a taxa de aprendizado** e verifique o impacto.  
- [x] **Varie a quantidade de épocas** e avalie o impacto.  
- [x] **Testar com a porta AND** (alterar o padrão de saída).  
- [x] **Extrair a função de ativação** para métodos separados.  
- [x] **Altere a função de ativação para Step** e compare.  
- [x] **Opcional:** implementei também para **3 entradas (função maioria)**.  

---

## 🛠️ Metodologia
- Implementei uma classe `Perceptron` com suporte para duas funções de ativação:
  - **Sigmoid** (regra delta, ajuste suave);
  - **Step** (regra clássica do perceptron, ajuste binário).
- O modelo foi treinado usando **SGD (Stochastic Gradient Descent)**, amostra por amostra.  
- Ao final de cada época, registrei **loss** e **acurácia** para análise de convergência.  
- Testei diferentes combinações de:
  - **Learning Rate (0.01 e 0.1)**
  - **Épocas (50 e 200)**
  - **Ativações (Sigmoid e Step)**
  - **Datasets:** OR (2 entradas), AND (2 entradas), MAJ3 (3 entradas).

---

## 📊 Resultados

### Demonstrações rápidas
- **OR (sigmoid)**:  
  - [0 0] → 0  
  - [0 1] → 1  
  - [1 0] → 1  
  - [1 1] → 1  

- **AND (step)**:  
  - [0 0] → 0  
  - [0 1] → 0  
  - [1 0] → 0  
  - [1 1] → 1  

- **MAJ3 (sigmoid, maioria)**:  
  - [0 0 0] → 0  
  - [0 0 1] → 0  
  - [0 1 0] → 0  
  - [0 1 1] → 1  
  - [1 0 0] → 0  
  - [1 0 1] → 1  
  - [1 1 0] → 1  
  - [1 1 1] → 1  

---

### 📑 Tabela Resumo (grid de experimentos)

| Tarefa | Ativação | LR   | Epochs | Acc  | Loss   |
|--------|----------|------|--------|------|--------|
| OR     | sigmoid  | 0.01 | 50     | 0.75 | 0.5530 |
| OR     | sigmoid  | 0.01 | 200    | 0.75 | 0.4039 |
| OR     | sigmoid  | 0.1  | 50     | 0.75 | 0.2867 |
| OR     | sigmoid  | 0.1  | 200    | 1.00 | 0.1112 |
| OR     | step     | 0.01 | 50     | 0.50 | 0.5000 |
| OR     | step     | 0.01 | 200    | 1.00 | 0.0000 |
| OR     | step     | 0.1  | 50     | 1.00 | 0.0000 |
| OR     | step     | 0.1  | 200    | 1.00 | 0.0000 |
| AND    | sigmoid  | 0.01 | 50     | 0.75 | 0.7281 |
| AND    | sigmoid  | 0.01 | 200    | 0.75 | 0.5725 |
| AND    | sigmoid  | 0.1  | 50     | 1.00 | 0.3996 |
| AND    | sigmoid  | 0.1  | 200    | 1.00 | 0.1729 |
| AND    | step     | 0.01 | 50     | 0.50 | 0.5000 |
| AND    | step     | 0.01 | 200    | 1.00 | 0.0000 |
| AND    | step     | 0.1  | 50     | 1.00 | 0.0000 |
| AND    | step     | 0.1  | 200    | 1.00 | 0.0000 |
| MAJ3   | sigmoid  | 0.01 | 50     | 0.75 | 0.6413 |
| MAJ3   | sigmoid  | 0.01 | 200    | 0.88 | 0.4513 |
| MAJ3   | sigmoid  | 0.1  | 50     | 1.00 | 0.2928 |
| MAJ3   | sigmoid  | 0.1  | 200    | 1.00 | 0.1161 |
| MAJ3   | step     | 0.01 | 50     | 0.75 | 0.2500 |
| MAJ3   | step     | 0.01 | 200    | 1.00 | 0.0000 |
| MAJ3   | step     | 0.1  | 50     | 1.00 | 0.0000 |
| MAJ3   | step     | 0.1  | 200    | 1.00 | 0.0000 |

---

## 🔎 Análise dos Resultados
- **Taxa de Aprendizado (LR)**  
  - LR = 0.01 → convergência mais lenta, alguns casos pararam em 0.75.  
  - LR = 0.1 → convergência rápida, chegando a 1.00 em menos épocas.  

- **Épocas**  
  - Mais épocas ajudaram a sair de acurácias medianas (0.50/0.75) para 1.00.  

- **Função de Ativação**  
  - **Step** funciona muito bem em tarefas linearmente separáveis (AND, OR, maioria).  
  - **Sigmoid** precisa de LR maior/mais épocas, mas dá uma curva de perda mais suave.  

- **3 Entradas (Majoritária)**  
  - O perceptron aprendeu a regra de maioria.  
  - Com LR 0.1 e poucas épocas, já alcançou 1.00.  

---

## 🏁 Conclusão
A implementação do Perceptron do zero mostrou que:  
- **Taxas de aprendizado maiores (0.1)** aceleram a convergência.  
- **Mais épocas** aumentam a chance de acerto total em tarefas simples.  
- **Step** é eficiente para problemas linearmente separáveis, atingindo 100% facilmente.  
- **Sigmoid** exige mais treino, mas é útil por permitir análise via função de perda.  
- A extensão para **3 entradas** também foi bem-sucedida, reforçando a flexibilidade do modelo.  

---

## ▶️ Como Executar
1. Tenha **Python 3.x** e instale o NumPy:  
   ```bash
   pip install numpy
   ```
2. Salve o código no arquivo `perceptron_marian.py`.  
3. Rode no terminal:  
   ```bash
   python perceptron_marian.py
   ```
4. O programa mostrará:
   - Demonstrações rápidas (OR, AND, MAJ3);  
   - Experimentos variados;  
   - A tabela resumo pronta para análise.  
