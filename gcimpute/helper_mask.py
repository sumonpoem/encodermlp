import numpy as np 

def mask_types(X, mask_num, seed, var_types):
    """
    Masks mask_num entries of the continuous, ordinal, and binary columns of X
    """
    X = np.asarray(X)
    p = sum([len(x) for x in var_types.values()])
    if X.shape[1] != p:
        print('Inconsistent data and var types')
        raise
    X_masked = np.copy(X)
    mask_indices = []
    num_rows, num_cols = X_masked.shape
    num_cols_type = num_cols // 3
    rng = np.random.default_rng(seed)
    for _type, _index in var_types.items():
        for i, row in enumerate(X_masked):
            if len(_index)>0:
                rand_idx = rng.choice(_index, mask_num, False)
                row[rand_idx] = np.nan

    return X_masked
    

def mask_MCAR(X, mask_fraction, seed=1, allow_empty_row=False, silence_rate=0.01):
    """
    Masks mask_fraction entries of X, raising a value error if an entire row is masked
    """

    """ 
    实现了一个MCAR（Missing Completely At Random）掩蔽过程，用于模拟数据中的随机缺失情况。
    用户可以通过调整mask_fraction参数来控制掩蔽的比例，通过seed参数来控制掩蔽的随机性，
    以及通过allow_empty_row参数来决定是否允许整行数据被掩蔽。此外，还通过silence_rate参数提供了一个静默率，
    用于调整对实际掩蔽比例的容忍度。
    """
    # 定义一个函数mask_MCAR，它接受输入矩阵X，要掩蔽的比例mask_fraction，随机种子seed，
    # 是否允许空行的标志allow_empty_row，以及静默率silence_rate（用于调整实际掩蔽比例的容忍度）
    X = np.asarray(X)
    # 将输入X转换为numpy数组，确保后续操作基于numpy数组进行
    rng = np.random.default_rng(seed)
    # 使用给定的随机种子初始化一个随机数生成器rng
    X_masked = np.copy(X)
    # 创建X的一个副本X_masked，用于后续操作而不改变原始数据X
    obs_coors = np.argwhere(~np.isnan(X))
    # 找到X中所有非NaN值的坐标，存储在obs_coors中
    n_obs = obs_coors.shape[0]
    # 计算非NaN值的总数，即obs_coors的行数
    n,p = X.shape
    # 获取X的行数和列数

    mask_indices = rng.choice(n_obs, size=int(mask_fraction*n_obs), replace=False)
    # 从所有非NaN值的索引中随机选择一部分（数量为总非NaN值数量的mask_fraction比例），这些索引将用于掩蔽操作
    mask_coors = obs_coors[mask_indices]
    # 使用选定的索引从obs_coors中提取相应的坐标，这些坐标将被掩蔽
    X_masked[mask_coors[:,0], mask_coors[:,1]] = np.nan
    # 在X_masked中，将上一步选定的坐标对应的值设置为NaN，实现掩蔽操作
    which_empty = np.flatnonzero((~np.isnan(X_masked)).sum(axis=1) == 0)
    # 检查X_masked中哪些行全部被掩蔽（即哪些行全为NaN），将这些行的索引存储在which_empty中
    if not allow_empty_row:
        # 如果不允许有空行，执行以下操作
        for row in which_empty:
            # 遍历所有为NaN的行
            obs_loc = np.flatnonzero(~np.isnan(X[row,:]))
            # 找到原始数据X中对应行的非NaN值的索引
            index = rng.choice(obs_loc, size=1)
            # 从这些非NaN值的索引中随机选择一个，用于恢复X_masked中该行的一个值
            X_masked[row,index] = X[row,index]
            # 使用原始数据X中的值恢复X_masked中该行的一个值，防止整行都为NaN

        r = (np.isnan(X_masked).sum() - (n*p-n_obs))/n_obs
        # 计算实际掩蔽的比例，注意这里先减去(n*p-n_obs)，即原始数据中NaN值的总数，以得到新引入的NaN值数量
        if r<mask_fraction-silence_rate:
            # 如果实际掩蔽比例低于目标掩蔽比例减去静默率，则打印实际掩蔽比例
            print(f'Actual masking ratio: {np.round(r, 4)}')
    return X_masked
    # 返回掩蔽后的数据X_masked
    """
    count = 0
    while True:
        # the masking is acceptable if there is no empty row
        if allow_empty_row or np.isnan(X_masked).sum(axis=1).max() < p:
            break
        else:
            count += 1
            X_masked = np.copy(X)
        if count == max_try:
            raise ValueError("Failure in masking data without empty rows")
    return X_masked
    """

def split_mask_val_test(X_mask, X, val_ratio = 0.5, rng = None, seed = 1):
    if rng is None:
        rng = np.random.default_rng(seed)
    mask_coors = np.argwhere(~np.isnan(X) & np.isnan(X_mask))
    n = len(mask_coors)
    index_val = rng.choice(np.arange(n), size=int(n*val_ratio), replace=False)
    index_test = np.setdiff1d(np.arange(n), index_val)
    r = {'validation':X_mask.copy(), 'test':X_mask.copy()}
    loc = {'validation':index_val, 'test':index_test}
    for name,v in loc.items():
        r[name][mask_coors[v,0], mask_coors[v,1]] = X[mask_coors[v,0], mask_coors[v,1]]
    return r
    

