import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.random_projection import SparseRandomProjection, GaussianRandomProjection, johnson_lindenstrauss_min_dim
from sklearn.metrics import accuracy_score, pairwise_distances

def main():
    print("1. Carregando o dataset MNIST (784 dimensões)...")
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
    
    X = X[:70000]
    y = y[:70000]
    
    print(f"Quantidade de dados: {X.shape[0]} amostras.")
    print(f"Dimensionalidade original: {X.shape[1]}")

    # 80% treino, 20% teste
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("\n2. Iniciando treinamento original...")
    knn_original = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
    
    start_train_orig = time.time()
    knn_original.fit(X_train, y_train)
    time_train_orig = time.time() - start_train_orig
    
    start_pred_orig = time.time()
    y_pred_orig = knn_original.predict(X_test)
    time_pred_orig = time.time() - start_pred_orig
    
    acc_orig = accuracy_score(y_test, y_pred_orig)
    print(f"[Original] Tempo de Treino: {time_train_orig:.4f}s")
    print(f"[Original] Tempo de Predição: {time_pred_orig:.4f}s")
    print(f"[Original] Acurácia: {acc_orig:.4f}")

    print("\n3. Aplicando o Lema JL")
    epsilon = 0.5
    n_samples = X_train.shape[0]
    
    min_dim = johnson_lindenstrauss_min_dim(n_samples=n_samples, eps=epsilon)
    print(f"Dimensão mínima sugerida pelo Lema (eps={epsilon}): {min_dim}")
    
    jl_transformer = GaussianRandomProjection(n_components=min_dim, random_state=42)

    start_transform = time.time()
    X_train_jl = jl_transformer.fit_transform(X_train)
    X_test_jl = jl_transformer.transform(X_test)
    time_transform = time.time() - start_transform
    print(f"Tempo para aplicar a projeção: {time_transform:.4f}s")

    print("\n4. Iniciando treinamento com Dados Reduzidos (JL)...")
    knn_jl = KNeighborsClassifier(n_neighbors=5)
    
    start_train_jl = time.time()
    knn_jl.fit(X_train_jl, y_train)
    time_train_jl = time.time() - start_train_jl
    
    start_pred_jl = time.time()
    y_pred_jl = knn_jl.predict(X_test_jl)
    time_pred_jl = time.time() - start_pred_jl
    
    acc_jl = accuracy_score(y_test, y_pred_jl)
    print(f"[JL] Tempo de Treino: {time_train_jl:.4f}s")
    print(f"[JL] Tempo de Predição: {time_pred_jl:.4f}s")
    print(f"[JL] Acurácia: {acc_jl:.4f}")

    print("\n5. Aplicando via matriz esparsa...")
    jl_transformer_sparse = SparseRandomProjection(n_components=min_dim, random_state=42)
    
    start_transform_sparse = time.time()
    X_train_jl_sparse = jl_transformer_sparse.fit_transform(X_train)
    X_test_jl_sparse = jl_transformer_sparse.transform(X_test)
    time_transform_sparse = time.time() - start_transform_sparse
    print(f"Tempo para aplicar a projeção de achlioptas: {time_transform:.4f}s")

    print("\n4. Iniciando treinamento com Dados Reduzidos (JL)...")
    knn_jl_sparse = KNeighborsClassifier(n_neighbors=5)
    
    start_train_jl_sparse = time.time()
    knn_jl_sparse.fit(X_train_jl_sparse, y_train)
    time_train_jl_sparse = time.time() - start_train_jl_sparse
    
    start_pred_jl_sparse = time.time()
    y_pred_jl_sparse = knn_jl_sparse.predict(X_test_jl_sparse)
    time_pred_jl_sparse = time.time() - start_pred_jl_sparse
    
    acc_jl_sparse = accuracy_score(y_test, y_pred_jl_sparse)
    print(f"[JL] Tempo de Treino: {time_train_jl_sparse:.4f}s")
    print(f"[JL] Tempo de Predição: {time_pred_jl_sparse:.4f}s")
    print(f"[JL] Acurácia: {acc_jl_sparse:.4f}")


    print("\n5. Gerando gráficos...")
    indices = np.random.choice(X_test.shape[0], 300, replace=False)
    X_subset_orig = X_test[indices]
    X_subset_jl = X_test_jl[indices]
    X_subset_jl_sparse = X_test_jl_sparse[indices]
    
    dists_orig = pairwise_distances(X_subset_orig).flatten()
    dists_jl = pairwise_distances(X_subset_jl).flatten()
    dists_jl_sparse = pairwise_distances(X_subset_jl_sparse).flatten()
    
    non_zero = dists_orig > 0
    dists_orig = dists_orig[non_zero]
    dists_jl = dists_jl[non_zero]
    dists_jl_sparse = dists_jl_sparse[non_zero]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # (Tempo vs Acuracia) 
    labels = ['Original', 'JL (Densa)', 'JL (Esparsa)']
    times = [time_pred_orig, time_pred_jl, time_pred_jl_sparse]
    accs = [acc_orig, acc_jl, acc_jl_sparse]

    bars = ax1.bar(labels, times, color=['#4C72B0', '#55A868', '#C44E52'], alpha=0.8)
    ax1.set_ylabel('Tempo de Predição (segundos)')
    ax1.set_title('Comparação de Tempo de Inferência')
    
    for i, bar in enumerate(bars):
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + (max(times)*0.02), 
                 f'Acc: {accs[i]*100:.1f}%', ha='center', fontweight='bold')

    ax2.scatter(dists_orig, dists_jl, alpha=0.3, s=15, color='#55A868', label='JL Densa')
    ax2.scatter(dists_orig, dists_jl_sparse, alpha=0.3, s=15, color='#C44E52', marker='x', label='JL Esparsa')
    
    max_val = max(dists_orig)
    ax2.plot([0, max_val], [0, max_val], 'k--', lw=2, label='Preservação Perfeita (y=x)')
    
    ax2.set_xlabel('Distância Euclidiana no Espaço Original')
    ax2.set_ylabel('Distância Euclidiana no Espaço Projetado')
    ax2.set_title('Conservação da Distância Par a Par')
    ax2.legend()

    arquivo_png = 'jl_knn_01.png'
    plt.savefig(arquivo_png, dpi=300, bbox_inches='tight')
    print(f"Gráfico salvo com sucesso: {arquivo_png}")
    
    plt.show()

if __name__ == "__main__":
    main()
