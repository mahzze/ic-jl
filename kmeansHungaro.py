import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import SparseRandomProjection

# =============================================================
# FUNÇÃO AUXILIAR CORRIGIDA (Correspondência 1-para-1)
# =============================================================
def mapear_clusters_para_digitos_1_pra_1(kmeans_labels, true_labels, n_clusters):
    cm = confusion_matrix(true_labels, kmeans_labels, labels=range(n_clusters))
    
    row_ind, col_ind = linear_sum_assignment(-cm)
    
    mapeamento = np.zeros(n_clusters, dtype=int)
    for digito_real, id_cluster in zip(row_ind, col_ind):
        mapeamento[id_cluster] = digito_real
        
    return mapeamento

def criar_grelha_2d(X_2d, resolucao=300):
    x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
    y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolucao), 
        np.linspace(y_min, y_max, resolucao)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    return xx, yy, grid


# =============================================================
# PREPARAÇÃO DOS DADOS
# =============================================================
print("A carregar o conjunto de dados MNIST...")
mnist = fetch_openml("mnist_784", version=1, parser="auto")
X, y = mnist.data.to_numpy(), mnist.target.astype(int).to_numpy()

# Amostragem (5000 amostras)
np.random.seed(42)
subset_indices = np.random.choice(X.shape[0], 5000, replace=False)
X_subset = X[subset_indices]
y_subset = y[subset_indices] # Precisamos das etiquetas reais para o mapeamento

# Normalização
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_subset)

n_digits = 10
cmap = plt.get_cmap("tab10")
colors = [cmap(i) for i in range(n_digits)]

# Configuração da figura
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
pcolormesh_params = {"cmap": cmap, "alpha": 0.5, "shading": "auto", "vmin": 0, "vmax": 9}


# =============================================================
# MODELO 1: Controle (784D Original) - Superior Esquerdo [0, 0]
# =============================================================
print("A treinar o Modelo 1 (Controlo - 784D Originais)...")
kmeans_1 = KMeans(n_clusters=n_digits, n_init=10, random_state=42)
kmeans_1.fit(X_scaled)
mapa_1 = mapear_clusters_para_digitos_1_pra_1(kmeans_1.labels_, y_subset, n_digits)

pca_vis = PCA(n_components=2, random_state=42)
X_vis = pca_vis.fit_transform(X_scaled)
centroids_2d = pca_vis.transform(kmeans_1.cluster_centers_)

xx, yy, grid_2d = criar_grelha_2d(X_vis)

dists = np.linalg.norm(grid_2d[:, np.newaxis, :] - centroids_2d[np.newaxis, :, :], axis=2)
Z_1_bruto = np.argmin(dists, axis=1)
Z_1_mapeado = mapa_1[Z_1_bruto].reshape(xx.shape)

axes[0, 0].pcolormesh(xx, yy, Z_1_mapeado, **pcolormesh_params)
axes[0, 0].set_title("Modelo 1: Controle (784D Original)\n", fontsize=11)


# =============================================================
# MODELO 2: PCA Padrão (2D) - Superior Direito [0, 1]
# =============================================================
pca_base = PCA(n_components=2, random_state=42)
X_pca_base = pca_base.fit_transform(X_scaled)

kmeans_2 = KMeans(n_clusters=n_digits, n_init=10, random_state=42)
kmeans_2.fit(X_pca_base)
mapa_2 = mapear_clusters_para_digitos_1_pra_1(kmeans_2.labels_, y_subset, n_digits)

xx, yy, grid_2d = criar_grelha_2d(X_pca_base)
Z_2_bruto = kmeans_2.predict(grid_2d)
Z_2_mapeado = mapa_2[Z_2_bruto].reshape(xx.shape)

axes[0, 1].pcolormesh(xx, yy, Z_2_mapeado, **pcolormesh_params)
axes[0, 1].set_title("Modelo 2: PCA (2 Componentes)\n", fontsize=11)


# =============================================================
# MODELO 3: PCA com Whiten (2D) - Inferior Esquerdo [1, 0]
# =============================================================
pca_whiten = PCA(n_components=2, whiten=True, random_state=42)
X_pca_whiten = pca_whiten.fit_transform(X_scaled)

kmeans_3 = KMeans(n_clusters=n_digits, n_init=10, random_state=42)
kmeans_3.fit(X_pca_whiten)
mapa_3 = mapear_clusters_para_digitos_1_pra_1(kmeans_3.labels_, y_subset, n_digits)

xx, yy, grid_2d = criar_grelha_2d(X_pca_whiten)
Z_3_bruto = kmeans_3.predict(grid_2d)
Z_3_mapeado = mapa_3[Z_3_bruto].reshape(xx.shape)

axes[1, 0].pcolormesh(xx, yy, Z_3_mapeado, **pcolormesh_params)
axes[1, 0].set_title("Modelo 3: PCA com Whiten (2 Componentes)\n", fontsize=11)


# =============================================================
# MODELO 4: Projeções Aleatórias Esparsas - Inferior Direito [1, 1]
# =============================================================
srp_model = SparseRandomProjection(n_components=2, random_state=42)
X_srp = srp_model.fit_transform(X_scaled)

kmeans_4 = KMeans(n_clusters=n_digits, n_init=10, random_state=42)
kmeans_4.fit(X_srp)
mapa_4 = mapear_clusters_para_digitos_1_pra_1(kmeans_4.labels_, y_subset, n_digits)

xx, yy, grid_2d = criar_grelha_2d(X_srp)
Z_4_bruto = kmeans_4.predict(grid_2d)
Z_4_mapeado = mapa_4[Z_4_bruto].reshape(xx.shape)

axes[1, 1].pcolormesh(xx, yy, Z_4_mapeado, **pcolormesh_params)
axes[1, 1].set_title("Modelo 4: Projeções Aleatórias Esparsas (2D)\n", fontsize=11)


# =============================================================
# LEGENDA GLOBAL E AJUSTES DE ESPAÇAMENTO (LAYOUT 2x2)
# =============================================================
legend_handles = [
    plt.Line2D(
        [0], [0], marker="s", color="w", label=f"Dígito {i}",
        markerfacecolor=colors[i], markersize=10,
        markeredgecolor="k", markeredgewidth=0.5,
    )
    for i in range(10)
]

fig.subplots_adjust(bottom=0.14, top=0.92, hspace=0.3, wspace=0.2)

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=5,
    title="Legenda das Regiões de Voronoi por Dígito (Cores Consistentes)",
    bbox_to_anchor=(0.5, 0.02),
    fontsize=10,
    title_fontsize=11,
)

plt.savefig("kmeans_consistente_exato.png", bbox_inches="tight")
print("Gráfico 2x2 guardado com sucesso como 'kmeans_consistente_exato.png'.")
