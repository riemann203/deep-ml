import numpy as np

def pca_color_augmentation(image: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    matrix = image.reshape(-1, 3).astype(float)

    covariance_matrix = np.cov(matrix, rowvar=False)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    distortion = eigenvectors @ (
        alpha * np.sqrt(np.maximum(eigenvalues, 0))
    )

    return np.clip(image + distortion, 0, 255)