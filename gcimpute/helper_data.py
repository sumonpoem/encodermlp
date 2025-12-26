import numpy as np
from scipy.stats import random_correlation, norm, expon
from importlib_resources import files
import pandas as pd
from functools import partial

def _cont_to_ord(x, k, rng, by = 'dist', qmin=0.05, qmax=0.95):
    """
    convert entries of x to an ordinal with k levels (0, 1, ..., k-1) using thresholds selected by one choice of the following:
    by = 'dist': select evenly spaced thresholds
    by = 'quantile': select random observations between .05 quantile and .95 quantile as thresholds
    """
    std_dev = np.std(x)
    if by == 'dist':
        # length of k-1 
        # the head and the tail are removed because no value is smaller than the head and 
        # no value is larger than the tail
        cutoffs = np.linspace(np.min(x), np.max(x), k+1)[1:-1]
    elif by == 'quantile':
        # samping cutoffs from 5% quantile to 95% quantile 
        select = (x>np.quantile(x, qmin)) & (x<np.quantile(x, qmax))
        if sum(select)<k:
            raise ValueError(f'Cannot ordinalize the variable because there are fewer than {k} observations from .05 percentile to .95 percentile')
        cutoffs = rng.choice(x[select], k-1, replace = False)
    else:
        raise ValueError('Unsupported cutoff_by option')
    ords = np.digitize(x, np.sort(cutoffs))
    return ords


def cont_to_ord(x, k, by = 'dist', seed=1, max_try=20, qmin=0.05, qmax=0.95, random_generator=None):
    """
    convert entries of x to an ordinal with k levels using thresholds selected by one choice of the following:
    by = 'dist': select evenly spaced thresholds
    by = 'quantile': select random observations between .05 quantile and .95 quantile as thresholds
    by = 'sampling': select random samples from standard normal distribution as thresholds
    """
    if random_generator is None:
        rng = np.random.default_rng(seed)
    else:
        rng = random_generator
    success = False
    for _ in range(max_try):
        result = _cont_to_ord(x,k,rng,by=by,qmin=qmin,qmax=qmax)
        if len(np.unique(result))==k:
            success = True
            break
    if not success:
        print("Failure: the ordinalized variable always has fewer than {k} levels in {max_try} attempts")
        raise
    return result

def generate_sigma(seed=1, p=15, random_generator=None):
    '''
    Generate a random correlation matrix 
    '''
    if random_generator is None:
        rng = np.random.default_rng(seed)
    else:
        rng = random_generator
    W = rng.normal(size=(p, p))
    covariance = np.matmul(W, W.T)
    D = np.diagonal(covariance)
    D_neg_half = np.diag(1.0/np.sqrt(D))
    return np.matmul(np.matmul(D_neg_half, covariance), D_neg_half)

def generate_LRGC(var_types, rank, sigma, n=500, ord_num=5, cont_transform=lambda x:x, seed=1, ordinalize_by='dist', random_generator=None):
    cont_index = var_types['cont'] if 'cont' in var_types else []
    ord_index = var_types['ord'] if 'ord' in var_types else []
    bin_index = var_types['bin'] if 'bin' in var_types else []
    all_index = cont_index + ord_index + bin_index
    p = len(all_index)

    if random_generator is None:
        rng = np.random.default_rng(seed)
    else:
        rng = random_generator
    W = rng.normal(size=(p,rank))
    # TODO: check everything of this form with APPLY
    for i in range(W.shape[0]):
        W[i,:] = W[i,:]/np.sqrt(np.sum(np.square(W[i,:]))) * np.sqrt(1 - sigma)
    Z = np.dot(rng.normal(size=(n,rank)), W.T) + rng.normal(size=(n,p), scale=np.sqrt(sigma))
    X_true = Z
    if len(cont_index)>0:
        X_true[:,cont_index] = cont_transform(X_true[:,cont_index])
    for ind in bin_index:
        X_true[:,ind] = cont_to_ord(Z[:,ind], k=2, by=ordinalize_by, random_generator=rng)
    for ind in ord_index:
         X_true[:,ind] = cont_to_ord(Z[:,ind], k=ord_num, by=ordinalize_by, random_generator=rng)
    return X_true, W


def generate_mixed_from_gc(sigma=None, n=2000, seed=1,
                           var_types = {'cont':list(range(5)), 'ord':list(range(5, 10)), 'bin':list(range(10, 15))},
                           cont_transform = lambda x: expon.ppf(norm.cdf(x), scale=3),
                           ord_transform = None,
                           cutoff_by='quantile', qmin=0.05, qmax=0.95,
                           random_generator=None):
    '''
    sigma: either a single correlation matrix or a list of correlation matrices
    '''
    if random_generator is None:
        rng = np.random.default_rng(seed)
    else:
        rng = random_generator

    if sigma is None:
        sigma = generate_sigma(p = sum([len(x) for x in var_types.values()]), random_generator=rng)
    if not isinstance(sigma, list):
        sigma = [sigma]
    cont_index = var_types['cont'] if 'cont' in var_types else []
    ord_index = var_types['ord'] if 'ord' in var_types else []
    bin_index = var_types['bin'] if 'bin' in var_types else []
    all_index = cont_index + ord_index + bin_index
    p = len(all_index)
    if min(all_index)!=0 or max(all_index) != (p-1) or len(set(all_index)) != p:
        raise ValueError('Inconcistent specification of variable types indexing')
    if sigma[0].shape[1] != p :
        raise ValueError('Inconcistent dimension between variable lengths and copula correlation')
    X = np.concatenate([rng.multivariate_normal(np.zeros(p), s, size=n) for s in sigma], axis=0)
    # marginal transformation
    # continuous
    X[:,cont_index] = cont_transform(X[:,cont_index])
    # ordinal
    if ord_transform is None:
        for ind in ord_index:
            X[:,ind] = cont_to_ord(X[:,ind], k=5, by=cutoff_by, random_generator=rng)
    else:
        X[:, ord_index] = ord_transform(X[:, ord_index])
    # binary
    for ind in bin_index:
        X[:,ind] = cont_to_ord(X[:,ind], k=2, by=cutoff_by, random_generator=rng, qmin=qmin, qmax=qmax)
    return X

def load_GSS(cols = 'tutorial', to_array = False, flipping = True):
    """
    Return a subset of General social survey (GSS) datasets selected in year 2014,
    consisting of 18 variables and 2538 subjects.
    """
    with files('gcimpute').joinpath('data/GSS_2014_18var.csv') as fp:
        # 读取cvs文件，并将第一列作为索引列
        data = pd.read_csv(fp, index_col=0)
    data.rename(columns={'CLASS_':'CLASS'}, inplace=True)
    # 在DataFrame中重命名列'CLASS_'为'CLASS'，就地修改（不返回新对象）

    # flip integer codes in some variables so that higher integers always mean higher 'degree'
    # for example, originally small values of STRESS mean more severe STRESS. We flip the integer values so that
    # large values of STRESS mean more severe STRESS
    if flipping:
        flipping_set = ['STRESS', 'SLPPRBLM', 'WKSMOOTH', 'UNEMP', 'SATFIN', 'SATJOB', 'LIFE', 'HEALTH', 'HAPPY', 'SOCBAR']
        # 定义一个列表，包含需要反转整数值的列名
        for col in flipping_set:
            _col = data[col]
            # 获取当前列的数据
            data[col] = -_col + _col.max() + _col.min()
            # 反转整数值
    _cols = data.columns.tolist()
    # 获取DataFrame中所有列名的列表

    if isinstance(cols, str):
        # 如果cols是一个字符串
        if cols == 'tutorial':
            # 替换为特定的列
            # age degree rincome class satjob weekswrk happy health
            cols = ['AGE', 'DEGREE', 'RINCOME', 'CLASS', 'SATJOB', 'WEEKSWRK', 'HAPPY', 'HEALTH']
        elif cols == 'KDD':
            # 选择所有列
            cols = _cols
    if isinstance(cols, list):
        # 如果cols是一个列表
        try:
            # 尝试从DataFrame中选择cols指定的列
            data = data[cols]
        except KeyError:
            # cols中国的任何一个列名在DataFrame中不存在，抛出错误
            print(f'{cols} must be a subset of {_cols}')
            raise
    else:
        # cols既不是字符串也不是列
        print('Invalid cols argument')
        raise
    # 如果to_array为True，则返回DataFrame的numpy数组表示；否则返回DataFrame本身
    return np.array(data) if to_array else data

def load_movielens1m(num = 150, min_obs = 2, verbose = False):
    assert num <= 501
    with files('gcimpute').joinpath('data/movielens1m_top501.csv') as fp:
        data = pd.read_csv(fp, index_col=0).to_numpy()
    # select columns
    thre = np.sort(np.isnan(data).mean(axis=0))[num-1]
    index = np.isnan(data).mean(axis=0) <= thre
    data = data[:,index]
    # select rows
    index = (~np.isnan(data)).sum(axis=1) >= min_obs
    data = data[index]
    if verbose:
        n,p=data.shape
        obs_ratio=(~np.isnan(data)).mean()
        print(f'The loaded dataset consists of {n} users and {p} movies with {obs_ratio*100:.1f}% ratings observed')
    return data


def load_FRED():
    with files('gcimpute').joinpath('data/FRED_selected.csv') as fp:
        data = pd.read_csv(fp, index_col=0)
    data.index = pd.to_datetime(data.index)
    return data

def load_whitewine():
    with files('gcimpute').joinpath('data/winequality-white.csv') as fp:
        data = pd.read_csv(fp, sep=';')
    return data
