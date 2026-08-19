import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.cluster import KMeans
from sklearn.random_projection import GaussianRandomProjection, johnson_lindenstrauss_min_dim
from sklearn.metrics import silhouette_score, pairwise_distances

def main():
    print("1. Carregando o dataset Gisette (5000 dimensões)...")
    X, _ = fetch_openml('gisette', return_X_y=True, as_frame=False)
    
    X = X[:7000]
    
    n_samples, n_features = X.shape
    print(f"Quantidade de dados: {n_samples} amostras.")
    print(f"Dimensionalidade original: {n_features}")

    print("\n2. Iniciando clusterização K-Means Direta (Original)...")
    kmeans_orig = KMeans(n_clusters=2, random_state=42, n_init='auto')
    
    start_time_orig = time.time()
    labels_orig = kmeans_orig.fit_predict(X)
    time_orig = time.time() - start_time_orig
    
    print("Calculando a pontuação de Silhueta (isso pode demorar em 5000D)...")
    sil_orig = silhouette_score(X, labels_orig)
    
    print(f"[Original] Tempo K-Means: {time_orig:.4f}s")
    print(f"[Original] Silhouette Score: {sil_orig:.4f}")

    print("\n3. Aplicando o Lema de Johnson-Lindenstrauss...")
    
    epsilon = 0.2
    
    min_dim = johnson_lindenstrauss_min_dim(n_samples=n_samples, eps=epsilon)
    print(f"Dimensão mínima sugerida pelo Lema (eps={epsilon}): {min_dim}")
    
    jl_transformer = GaussianRandomProjection(n_components=min_dim, random_state=42)
    
    start_transform = time.time()
    X_jl = jl_transformer.fit_transform(X)
    time_transform = time.time() - start_transform
    print(f"Tempo para aplicar a projeção: {time_transform:.4f}s")

    print(f"\n4. Iniciando clusterização K-Means com Dados Reduzidos ({min_dim}D)...")
    kmeans_jl = KMeans(n_clusters=2, random_state=42, n_init='auto')
    
    start_time_jl = time.time()
    labels_jl = kmeans_jl.fit_predict(X_jl)
    time_jl = time.time() - start_time_jl
    
    sil_jl = silhouette_score(X_jl, labels_jl)
    
    print(f"[JL] Tempo K-Means: {time_jl:.4f}s")
    print(f"[JL] Silhouette Score: {sil_jl:.4f}")

    print("\n5. Gerando gráficos da topologia dos clusters...")
    
    indices = np.random.choice(n_samples, 500, replace=False)
    X_subset_orig = X[indices]
    X_subset_jl = X_jl[indices]
    
    dists_orig = pairwise_distances(X_subset_orig).flatten()
    dists_jl = pairwise_distances(X_subset_jl).flatten()
    
    non_zero = dists_orig > 0
    dists_orig = dists_orig[non_zero]
    dists_jl = dists_jl[non_zero]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # grafico 1: comparativo de tempo de execuçao
    labels = ['K-Means (5000D)', f'K-Means ({min_dim}D)']
    times = [time_orig, time_jl]

    bars = ax1.bar(labels, times, color=['#9B59B6', '#3498DB'], alpha=0.8)
    ax1.set_ylabel('Tempo de Execução (segundos)', color='black')
    ax1.set_title('Redução do Custo Computacional do K-Means')
    
    for i, bar in enumerate(bars):
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + (max(times)*0.02), 
                 f'Silhueta: {sil_orig if i==0 else sil_jl:.3f}', 
                 ha='center', fontweight='bold')

    # grafico 2: preservaçao de distancia
    ax2.scatter(dists_orig, dists_jl, alpha=0.2, s=8, color='#2ECC71')
    
    max_dist = max(dists_orig)
    ax2.plot([0, max_dist], [0, max_dist], 'k--', lw=2, label='Isometria Perfeita (y=x)')
    
    ax2.plot([0, max_dist], [0, max_dist * (1 + epsilon)], 'r:', lw=1, label=f'+{epsilon*100}% Limite Superior')
    ax2.plot([0, max_dist], [0, max_dist * (1 - epsilon)], 'r:', lw=1, label=f'-{epsilon*100}% Limite Inferior')
    
    ax2.set_xlabel('Distância Original (5000D)')
    ax2.set_ylabel('Distância Projetada')
    ax2.set_title(f'Validação Visual do Lema de JL (eps={epsilon})')
    ax2.legend()

    plt.savefig("jl_kmeans_01.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()
