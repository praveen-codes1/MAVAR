import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import time
from data_processor import DP
from var2_model import VM


class MA:

    def __init__(self, k_v=3, alpha=1e-3, beta=1e-3, n_t=1000, l_b=4, i_s=1):

        self.k_v = k_v
        self.alpha = alpha
        self.beta = beta
        self.n_t = n_t
        self.l_b = l_b
        self.i_s = i_s

        self.m = VM(k_v)
        self.o = optim.Adam(self.m.parameters(), lr=beta)
        self.l_f = nn.MSELoss()

    def _c_l(self, y_h, y_a):
        # Calculate Causal Loss (MSE is a simple proxy for prediction error)
        return self.l_f(y_h, y_a)

    def _a_t(self, s_x1, s_x2, s_y):

        # 1. Clone the model for task-specific adaptation
        c_m = VM(self.k_v)
        c_m.load_state_dict(self.m.state_dict())

        # 2. Perform Inner Loop Adaptation
        for _ in range(self.i_s):
            y_h = c_m(s_x1, s_x2)
            l = self._c_l(y_h, s_y)

            # Calculate gradient with respect to cloned parameters
            g = torch.autograd.grad(l, c_m.parameters(), create_graph=True)

            # Update cloned parameters (Manual SGD)
            new_params = []
            for p, g_p in zip(c_m.parameters(), g):
                new_p = p - self.alpha * g_p
                new_params.append(new_p)

            # Update the cloned model's parameters
            param_names = [n for n, _ in c_m.named_parameters()]
            param_dict = dict(zip(param_names, new_params))
            c_m.load_state_dict(param_dict, strict=False)

        return c_m

    def _e_t(self, t, i):
        # Evaluate one task and return loss on query set

        (s_x1, s_x2, s_y), (q_x1, q_x2, q_y) = t

        # 1. Adapt model (Inner Loop)
        a_m = self._a_t(s_x1, s_x2, s_y)

        # 2. Calculate Meta-Loss on Query Set
        y_h = a_m(q_x1, q_x2)
        l_q = self._c_l(y_h, q_y)

        if i == 'test':
            return l_q, a_m.get_params()

        return l_q

    def t_m(self, dp):
        # Main Meta-Training Loop

        t_s = dp.t_s  # All tasks
        n_t = len(t_s)
        t_c = []

        for e in range(self.n_t):
            self.o.zero_grad()

            # Sample a batch of tasks
            i_b = np.random.choice(n_t, self.l_b, replace=False)
            l_b = []

            for i in i_b:
                t = t_s[i]
                l_q = self._e_t(t, 'train')
                l_b.append(l_q)

            # Aggregate Meta-Loss (sum over batch)
            m_l = torch.stack(l_b).sum()

            # Outer Loop Update
            m_l.backward()
            self.o.step()

            if e % 50 == 0:
                print(f"E: {e} | Loss: {m_l.item():.4f}")
                t_c.append(m_l.item())

        self._s_r(t_c, dp)  # Save results

    def _s_r(self, t_c, dp):
        # Save the final meta-initialization (theta*) and run test

        torch.save(self.m.state_dict(), 'results/theta_star.pt')

        # Run test on all tasks to track coefficients over time
        c_r = []
        for i, t in enumerate(dp.t_s):
            l_q, p_d = self._e_t(t, 'test')

            p1_c = p_d['p1'][0, 1]  # Causal effect of X1 (Volume) on Y (Returns)
            p2_c = p_d['p2'][0, 2]  # Causal effect of X2 (Volatility) on Y (Returns)

            c_r.append({'t_i': i, 'l': l_q.item(), 'p1_c': p1_c, 'p2_c': p2_c})

        pd.DataFrame(c_r).to_csv('results/causal_track_df.csv', index=False)


# --- Main Execution Block ---
if __name__ == '__main__':
    # 1. Data Setup (l_t=40 weeks, f_q='W', s_r=0.6)
    dp = DP(l_t=40, f_q='W', s_r=0.6)

    # 2. Model and Trainer Setup
    ma = MA(k_v=3, alpha=1e-3, beta=1e-3, n_t=2000, l_b=4, i_s=1)

    # 3. Train
    print("Starting MAML Training...")
    t0 = time.time()
    ma.t_m(dp)
    t1 = time.time()
    print(f"Training Complete. Time: {(t1 - t0) / 60:.2f} min")