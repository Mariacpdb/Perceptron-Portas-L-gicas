import numpy as np

# =========================================================
# Funções de ativação
# (eu deixei fora da classe porque quero poder trocar fácil)
# =========================================================
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def step(z):
    # degrau: retorna 1 quando z >= 0, senão 0
    return (z >= 0).astype(int)

# =========================================================
# Perceptron (meu modelo base)
# - Suporta 'sigmoid' (regra delta) e 'step' (regra do perceptron)
# - n_features é o número de entradas (sem contar o bias)
# - shuffle=True embaralha a cada época (eu gosto porque estabiliza o SGD)
# =========================================================
class Perceptron:
    def __init__(self, n_features, activation="sigmoid", learning_rate=0.1, epochs=100, seed=None, shuffle=True):
        """
        activation: 'sigmoid' ou 'step'
        """
        self.n_features = n_features
        self.activation = activation
        self.lr = learning_rate
        self.epochs = epochs
        self.shuffle = shuffle
        if seed is not None:
            np.random.seed(seed)
        # aqui eu junto pesos e bias no mesmo vetor (bias é a última posição)
        self.w = np.random.uniform(-1, 1, size=(n_features + 1,))
        # vou guardar perda e acurácia por época pra analisar depois
        self.history = {"loss": [], "acc": []}

    def _forward_raw(self, X):
        # adiciono uma coluna de 1s pra incorporar o bias na multiplicação
        Xb = np.c_[X, np.ones((X.shape[0], 1))]
        return Xb @ self.w

    def _activate(self, z):
        if self.activation == "sigmoid":
            return sigmoid(z)
        elif self.activation == "step":
            return step(z)
        else:
            raise ValueError("activation deve ser 'sigmoid' ou 'step'.")

    def predict_proba(self, X):
        # com sigmoid, isso é probabilidade; com step vira {0,1}
        z = self._forward_raw(X)
        if self.activation == "sigmoid":
            return sigmoid(z)
        return step(z).astype(float)

    def predict(self, X, threshold=0.5):
        # se for sigmoid, eu comparo com 0.5; no step já vem 0/1
        if self.activation == "sigmoid":
            return (self.predict_proba(X) > threshold).astype(int)
        return self._activate(self._forward_raw(X))

    def _loss(self, y, yhat):
        # quando uso sigmoid, uso log-loss; no step eu olho MSE só pra acompanhar
        eps = 1e-12
        if self.activation == "sigmoid":
            return -(y*np.log(yhat+eps) + (1-y)*np.log(1-yhat+eps)).mean()
        return ((y - yhat)**2).mean()

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)  # garanto vetor 1D

        for _ in range(self.epochs):
            # eu gosto de embaralhar a cada época (quando ativo o shuffle)
            if self.shuffle:
                idx = np.random.permutation(len(X))
                X, y = X[idx], y[idx]

            # treino amostra a amostra (SGD simples)
            for xi, yi in zip(X, y):
                z = np.dot(self.w[:-1], xi) + self.w[-1]
                if self.activation == "sigmoid":
                    yhat = sigmoid(z)
                    # regra delta: ajusto pesos na direção do erro (yi - yhat)
                    self.w[:-1] += self.lr * (yi - yhat) * xi
                    self.w[-1]  += self.lr * (yi - yhat)
                else:
                    # regra clássica do perceptron com ativação degrau
                    ypred = 1 if z >= 0 else 0
                    self.w[:-1] += self.lr * (yi - ypred) * xi
                    self.w[-1]  += self.lr * (yi - ypred)

            # no fim da época eu registro as métricas pra avaliar convergência
            yhat_proba = self.predict_proba(X)
            ypred = self.predict(X)
            self.history["loss"].append(self._loss(y, yhat_proba))
            self.history["acc"].append((ypred == y).mean())

        return self

# =========================================================
# Métricas simples (eu uso pra resumir os resultados)
# =========================================================
def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return (y_true == y_pred).mean()

def confusion_matrix(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, fn, tn

# =========================================================
# Helper pra rodar um experimento e já imprimir o que me interessa
# =========================================================
def run_experiment(name, X, y, activation, lr, epochs, seed=42, n_features=None, show_details=True):
    if n_features is None:
        n_features = X.shape[1]
    clf = Perceptron(
        n_features=n_features,
        activation=activation,
        learning_rate=lr,
        epochs=epochs,
        seed=seed,
        shuffle=True
    )
    clf.fit(X, y)
    y_pred = clf.predict(X)
    acc = accuracy(y, y_pred)
    tp, fp, fn, tn = confusion_matrix(y, y_pred)
    last_loss = clf.history["loss"][-1]
    last_acc = clf.history["acc"][-1]
    if show_details:
        print(f"\n[{name}] activation={activation}, lr={lr}, epochs={epochs}, seed={seed}")
        print(f"Pesos finais: {np.round(clf.w, 4)}   (w..., bias)")
        print(f"Acurácia final (hist): {last_acc:.3f} | Loss final: {last_loss:.4f}")
        print(f"Acurácia recalculada:  {acc:.3f} | Matriz confusão [tp, fp, fn, tn] = [{tp}, {fp}, {fn}, {tn}]")
    return {
        "name": name, "activation": activation, "lr": lr, "epochs": epochs,
        "acc": float(acc), "loss": float(last_loss), "weights": clf.w.copy()
    }

# =========================================================
# Datasets que eu vou usar: OR, AND (2 entradas) e maioria (3 entradas)
# =========================================================
def get_datasets():
    X2 = np.array([[0,0],[0,1],[1,0],[1,1]])
    y_or  = np.array([0,1,1,1])
    y_and = np.array([0,0,0,1])

    # 3 entradas: regra da maioria (>= 2 uns)
    X3 = np.array([
        [0,0,0],
        [0,0,1],
        [0,1,0],
        [0,1,1],
        [1,0,0],
        [1,0,1],
        [1,1,0],
        [1,1,1]
    ])
    y3 = np.array([0,0,0,1,0,1,1,1])
    return (X2, y_or, y_and), (X3, y3)

# =========================================================
# Execuções
# - Eu deixo uma parte “demo” (mostra predições) e uma parte “experimentos”
#   que eu usei pro relatório (vario ativação, taxa e épocas).
# =========================================================
if __name__ == "__main__":
    (X2, y_or, y_and), (X3, y3) = get_datasets()

    print("\n=== Demonstrações rápidas ===")
    # OR (sigmoid)
    print("\n--- Porta OR (sigmoid) ---")
    demo_or = Perceptron(n_features=2, activation="sigmoid", learning_rate=0.1, epochs=100, seed=42)
    demo_or.fit(X2, y_or)
    for x in X2:
        print(f"{x} -> {demo_or.predict(np.array([x]))[0]}")   # <-- aqui eu corrigi

    # AND (step)
    print("\n--- Porta AND (step) ---")
    demo_and = Perceptron(n_features=2, activation="step", learning_rate=0.1, epochs=50, seed=1)
    demo_and.fit(X2, y_and)
    for x in X2:
        print(f"{x} -> {demo_and.predict(np.array([x]))[0]}")  # <-- aqui também

    # 3 entradas (maioria, sigmoid)
    print("\n--- Porta de 3 entradas (sigmoid, maioria) ---")
    demo_3 = Perceptron(n_features=3, activation="sigmoid", learning_rate=0.1, epochs=200, seed=7)
    demo_3.fit(X3, y3)
    for x in X3:
        print(f"{x} -> {demo_3.predict(np.array([x]))[0]}")    # <-- e aqui

    print("\n=== Experimentos para o meu relatório (grid pequeno) ===")
    experiments = []
    # Grid para OR
    for act in ["sigmoid", "step"]:
        for lr in [0.01, 0.1]:
            for ep in [50, 200]:
                experiments.append(("OR", X2, y_or, act, lr, ep, 10))

    # Grid para AND
    for act in ["sigmoid", "step"]:
        for lr in [0.01, 0.1]:
            for ep in [50, 200]:
                experiments.append(("AND", X2, y_and, act, lr, ep, 11))

    # Grid para 3 entradas (maioria)
    for act in ["sigmoid", "step"]:
        for lr in [0.01, 0.1]:
            for ep in [50, 200]:
                experiments.append(("MAJ3", X3, y3, act, lr, ep, 12))

    results = []
    print("\nRodando meu grid de testes (eu olho pesos e métricas no final de cada setup):")
    for name, X, y, act, lr, ep, seed in experiments:
        res = run_experiment(name, X, y, act, lr, ep, seed=seed, n_features=X.shape[1], show_details=True)
        results.append(res)

    # Tabela que eu colo no relatório (acc e loss finais)
    print("\n=== Tabela Resumo (para o relatório) ===")
    header = f"{'Tarefa':<6}  {'Ativ.':<7}  {'LR':<5}  {'Epochs':<6}  {'Acc':<5}  {'Loss':<10}"
    print(header)
    print("-"*len(header))
    for r in results:
        print(f"{r['name']:<6}  {r['activation']:<7}  {r['lr']:<5}  {r['epochs']:<6}  {r['acc']:<5.2f}  {r['loss']:<10.4f}")
