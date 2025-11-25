import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset


class DP(Dataset):

    def __init__(self, f_n='AAPL.csv', l_t=30, f_q='W', s_r=0.6):
        self.l_t = l_t
        self.f_q = f_q
        self.s_r = s_r
        self.f_n = f_n

        d = self._l_d()
        d_p = self._p_d(d)
        d_n = self._n_d(d_p)
        self.t_s = self._c_t(d_n)

    def _l_d(self):
        d = pd.read_csv(self.f_n)
        d['Date'] = pd.to_datetime(d['Date'])
        d = d.set_index('Date').sort_index()
        return d

    def _p_d(self, d):
        d = d[['Adj Close', 'Volume', 'High', 'Low']]

        # Y: Log Returns
        d['Y'] = np.log(d['Adj Close'] / d['Adj Close'].shift(1))

        # X1: Log Volume
        d['X1'] = np.log(d['Volume'] + 1)

        # X2: Volatility (Parkinson's Range)
        d['X2'] = np.log(d['High'] / d['Low'])

        d = d.dropna()

        # Resample to weekly frequency
        d_r = d[['Y', 'X1', 'X2']].resample(self.f_q).mean()
        d_r = d_r.dropna()

        return d_r

    def _n_d(self, d):
        s = StandardScaler()
        d_a = s.fit_transform(d)
        d_n = pd.DataFrame(d_a, columns=d.columns)
        self.s = s
        return d_n

    def _c_t(self, d):
        n_p = len(d) // self.l_t
        t_s = []
        for i in range(n_p):
            t_d = d.iloc[i * self.l_t: (i + 1) * self.l_t]

            # Split into Support (d_sup) and Query (d_qry) sets
            i_s = int(self.l_t * self.s_r)
            d_sup = t_d.iloc[:i_s].values
            d_qry = t_d.iloc[i_s:].values

            # VAR(2) input transformation
            # Output: (N x 3), (N x 3), (N x 3) where N = T - 2

            # Support Set (Input for Inner Loop Training)
            s_y = d_sup[2:]  # Y_t
            s_x1 = d_sup[1:-1]  # Y_{t-1}
            s_x2 = d_sup[:-2]  # Y_{t-2}

            # Query Set (Input for Outer Loop Loss Calculation)
            q_y = d_qry[2:]  # Y_t
            q_x1 = d_qry[1:-1]  # Y_{t-1}
            q_x2 = d_qry[:-2]  # Y_{t-2}

            if len(s_y) > 0 and len(q_y) > 0:
                s_t = (torch.tensor(s_x1, dtype=torch.float32),
                       torch.tensor(s_x2, dtype=torch.float32),
                       torch.tensor(s_y, dtype=torch.float32))
                q_t = (torch.tensor(q_x1, dtype=torch.float32),
                       torch.tensor(q_x2, dtype=torch.float32),
                       torch.tensor(q_y, dtype=torch.float32))
                t_s.append((s_t, q_t))
        return t_s

    def __len__(self):
        return len(self.t_s)

    def __getitem__(self, idx):
        return self.t_s[idx]

    def get_scaler(self):
        return self.s

    """Key Details and Assumptions
    Initialization Parameters (__init__)
    f_n: File name (AAPL.csv).
    l_t: Length of each Task/Episode (e.g., 30 data points).
    f_q: Resampling frequency ('W' for weekly is assumed here, but adjustable).s_r: 
    Support Ratio (e.g., 0.6, meaning 60% of the task data is for adaptation).
    Variable Transformation (_p_d)
    $Y$: Log Returns (Y): Measures percentage price change.
    $X_1$: Log Volume (X1): Stabilizes the variance of volume over time.
    $X_2$: Range Volatility (X2): A simple measure of daily risk (High/Low).
    MAML Task Creation (_c_t)
    This function performs the most critical step: slicing each task into the Support Set (s_t) and the Query Set (q_t).
    It structures the data for $\text{VAR}(2)$: $Y_{t-1} \to s\_x1$, $Y_{t-2} \to s\_x2$, and $Y_t \to s\_y$. 
    This format is ready for the var2_model.py."""
