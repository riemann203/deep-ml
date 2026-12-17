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
    if strategy not in ('mean', 'median', 'mode'):
        raise ValueError(f"Invalid imputation strategy: {strategy}")
    if data.ndim != 2:
        raise ValueError("Input data must be a 2D array.")


    result = np.array(data, dtype=float, copy=True)
    for column in result.T:
        mask = np.isnan(column)
        if not mask.any or mask.all():
            continue

        valid = column[~mask]
        if strategy == 'mean':
            fill = valid.mean()
        elif strategy == 'median':
            fill = np.median(valid)
        elif strategy == 'mode':
            values, counts = np.unique(valid, return_counts=True)
            fill = values[counts.argmax()]

        column[mask] = fill

    return result