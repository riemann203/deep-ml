import numpy as np

def impute_missing_data(data: np.ndarray, strategy: str = 'mean') -> np.ndarray:
    """
    Impute missing values in a 2D array using the specified strategy.
    
    Args:
        data: 2D numpy array with missing values represented as np.nan
        strategy: Imputation strategy - 'mean', 'median', or 'mode'
        
    Returns:
        2D numpy array with missing values imputed
    """
    _, num_cols = data.shape
    for col_idx in range(num_cols):
        column = data[:, col_idx]
        if np.all(np.isnan(column)):
            continue

        if strategy == 'mean':
            fill = np.nanmean(column)
        elif strategy == 'median':
            fill = np.nanmedian(column)
        elif strategy == 'mode':
            valid = column[~np.isnan(column)]
            values, counts = np.unique(valid, return_counts=True)
            fill = values[np.argmax(counts)]

        column[np.isnan(column)] = fill
        data[:, col_idx] = column

    return data