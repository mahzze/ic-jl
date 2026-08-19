import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.random_projection import SparseRandomProjection, GaussianRandomProjection, johnson_lindenstrauss_min_dim
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.metrics import accuracy_score

def main():
    print("1. Carregando o dataset MNIST...")
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
    X, y = X[:70000], y[:70000].astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    epsilon = 0.5
    min_dim = johnson_lindenstrauss_min_dim(n_samples=X_train.shape[0], eps=epsilon)
    print(f"Dimensão alvo: {min_dim}D\n")

    # --- ORIGINAL ---
    knn_orig = KNeighborsClassifier(n_neighbors=5)
    knn_orig.fit(X_train, y_train)
    t0 = time.time()
    acc_orig = accuracy_score(y_test, knn_orig.predict(X_test))
    t_pred_orig = time.time() - t0

    # --- JL DENSA ---
    jl_dense = GaussianRandomProjection(n_components=min_dim, random_state=42)
    X_tr_dense, X_te_dense = jl_dense.fit_transform(X_train), jl_dense.transform(X_test)
    knn_dense = KNeighborsClassifier(n_neighbors=5).fit(X_tr_dense, y_train)
    t0 = time.time()
    acc_dense = accuracy_score(y_test, knn_dense.predict(X_te_dense))
    t_pred_dense = time.time() - t0

    # --- JL ESPARSA ---
    jl_sparse = SparseRandomProjection(n_components=min_dim, random_state=42)
    X_tr_sparse, X_te_sparse = jl_sparse.fit_transform(X_train), jl_sparse.transform(X_test)
    knn_sparse = KNeighborsClassifier(n_neighbors=5).fit(X_tr_sparse, y_train)
    t0 = time.time()
    acc_sparse = accuracy_score(y_test, knn_sparse.predict(X_te_sparse))
    t_pred_sparse = time.time() - t0

    # --- PCA ---
    pca = PCA(n_components=min_dim, random_state=42)
    X_tr_pca, X_te_pca = pca.fit_transform(X_train), pca.transform(X_test)
    knn_pca = KNeighborsClassifier(n_neighbors=5).fit(X_tr_pca, y_train)
    t0 = time.time()
    acc_pca = accuracy_score(y_test, knn_pca.predict(X_te_pca))
    t_pred_pca = time.time() - t0

    fig = plt.figure(figsize=(18, 6))

    # grafico 1: tempo de prediçao
    ax1 = plt.subplot(1, 3, 1)
    labels = ['Original', 'JL Densa', 'JL Esparsa', 'PCA']
    times = [t_pred_orig, t_pred_dense, t_pred_sparse, t_pred_pca]
    accs = [acc_orig, acc_dense, acc_sparse, acc_pca]
    
    bars = ax1.bar(labels, times, color=['#34495E', '#27AE60', '#C0392B', '#2980B9'])
    ax1.set_ylabel('Tempo de Predição (s)')
    ax1.set_title('Desempenho de Inferência')
    for i, b in enumerate(bars):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1, 
                 f'Acc: {accs[i]*100:.1f}%', ha='center', fontweight='bold', fontsize=9)

    # graficos 2 e 3: regioes de decisao em 2D (PCA vs JL)
    print("Gerando fronteiras de decisão (reduzindo para 2D)...")
    X_vis, y_vis = X_train[:2000], y_train[:2000]
    pca_2d = PCA(n_components=2, random_state=42).fit(X_vis)
    jl_2d = GaussianRandomProjection(n_components=2, random_state=42).fit(X_vis)
    
    knn_pca_2d = KNeighborsClassifier(n_neighbors=5).fit(pca_2d.transform(X_vis), y_vis)
    knn_jl_2d = KNeighborsClassifier(n_neighbors=5).fit(jl_2d.transform(X_vis), y_vis)

    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF', '#FFFFAA', '#FFAAFF', '#AFFFFF', '#FFDDAA', '#DDAAFF', '#DDDDDD', '#AAFFDD'])

    ax2 = plt.subplot(1, 3, 2)
    DecisionBoundaryDisplay.from_estimator(knn_pca_2d, pca_2d.transform(X_vis), cmap=cmap_light, ax=ax2, response_method="predict", plot_method="pcolormesh", shading="auto")
    ax2.scatter(pca_2d.transform(X_vis)[:, 0], pca_2d.transform(X_vis)[:, 1], c=y_vis, s=5, edgecolor='k', cmap='tab10')
    ax2.set_title('Regiões de Decisão (PCA 2D)')

    ax3 = plt.subplot(1, 3, 3)
    DecisionBoundaryDisplay.from_estimator(knn_jl_2d, jl_2d.transform(X_vis), cmap=cmap_light, ax=ax3, response_method="predict", plot_method="pcolormesh", shading="auto")
    ax3.scatter(jl_2d.transform(X_vis)[:, 0], jl_2d.transform(X_vis)[:, 1], c=y_vis, s=5, edgecolor='k', cmap='tab10')
    ax3.set_title('Regiões de Decisão (JL 2D)')

    plt.tight_layout()
    plt.savefig('jl_knn_02.png', dpi=300)
    plt.show()

if __name__ == "__main__":
    main()
