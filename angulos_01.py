import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.random_projection import SparseRandomProjection, johnson_lindenstrauss_min_dim
from sklearn.metrics.pairwise import cosine_similarity

def main():
    print("1. Carregando o dataset de textos (20 Newsgroups)...")

    # apenas 4 categorias
    categories = ['sci.space', 'comp.graphics', 'talk.politics.mideast', 'rec.autos']
    dataset = fetch_20newsgroups(subset='train', categories=categories)
    
    texts = dataset.data
    
    print("\n2. Vetorizando os textos (TF-IDF)...")
    # talvez deixar mais dimensoes?
    vectorizer = TfidfVectorizer(max_features=30000)
    X = vectorizer.fit_transform(texts)
    
    n_samples, n_features = X.shape
    print(f"Quantidade de documentos: {n_samples}")
    print(f"Dimensionalidade original (Vocabulário): {n_features}")

    print("\n3. Aplicando a Projeção Aleatória Esparsa de Achlioptas...")
    
    epsilon = 0.15
    min_dim = johnson_lindenstrauss_min_dim(n_samples=n_samples, eps=epsilon)
    print(f"Dimensão mínima sugerida (eps={epsilon}): {min_dim}")
    
    # density='auto' usa a de Achlioptas (1 / sqrt(n_features))
    jl_sparse = SparseRandomProjection(n_components=min_dim, density='auto', random_state=42)
    
    start_transform = time.time()
    X_jl = jl_sparse.fit_transform(X)
    time_transform = time.time() - start_transform
    print(f"Tempo da projeção esparsa: {time_transform:.4f}s")

    print("\n4. Calculando a Similaridade de Cossenos (Original vs Projetado)...")
    
    np.random.seed(42)
    indices = np.random.choice(n_samples, 500, replace=False)
    
    X_subset_orig = X[indices]
    X_subset_jl = X_jl[indices]
    
    sim_orig = cosine_similarity(X_subset_orig).flatten()
    sim_jl = cosine_similarity(X_subset_jl).flatten()
    
    non_self = sim_orig < 0.999
    sim_orig = sim_orig[non_self]
    sim_jl = sim_jl[non_self]

    print("\n5. Gerando gráficos em alta resolução (300 DPI)...")
    
    plt.figure(figsize=(8, 6))
    
    plt.scatter(sim_orig, sim_jl, alpha=0.1, s=5, color='#55A868')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Preservação Perfeita de Ângulo (y=x)')
    
    plt.xlabel(f'Similaridade de Cosseno Original ({n_features}D)')
    plt.ylabel(f'Similaridade de Cosseno Projetada ({min_dim}D)')
    plt.title('Lema JL: Preservação de Ângulos (Matriz Esparsa)')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    arquivo_png = 'jl_angulos_01.png'
    plt.savefig(arquivo_png, dpi=300, bbox_inches='tight')
    print(f"Gráfico salvo com sucesso: {arquivo_png}")
    
    plt.show()

if __name__ == "__main__":
    main()
