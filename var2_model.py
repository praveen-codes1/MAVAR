import torch
import torch.nn as nn


class VM(nn.Module):

    def __init__(self, k_v):
        super().__init__()
        self.k_v = k_v

        # Phi1: Coefficients for Y_{t-1} (k_v x k_v matrix)
        self.p1 = nn.Parameter(torch.Tensor(k_v, k_v))

        # Phi2: Coefficients for Y_{t-2} (k_v x k_v matrix)
        self.p2 = nn.Parameter(torch.Tensor(k_v, k_v))

        # c: Intercept vector (k_v x 1 vector)
        self.c = nn.Parameter(torch.Tensor(k_v, 1))

        self._i_p()

    def _i_p(self):
        # Initialize parameters
        nn.init.xavier_uniform_(self.p1)
        nn.init.xavier_uniform_(self.p2)
        nn.init.constant_(self.c, 0.0)

    def forward(self, x1, x2):
        # x1 is Y_{t-1}, x2 is Y_{t-2}
        # Input shapes are batch_size x k_v. We need to transpose for matrix mult.

        x1_t = x1.transpose(0, 1)  # k_v x B
        x2_t = x2.transpose(0, 1)  # k_v x B

        # Y_t_hat = c + Phi1 * Y_{t-1} + Phi2 * Y_{t-2}
        # (k_v x 1) + (k_v x k_v) @ (k_v x B) -> k_v x B
        y_h = self.c + self.p1 @ x1_t + self.p2 @ x2_t

        # Transpose back to (Batch x k_v) for consistency with PyTorch
        y_h = y_h.transpose(0, 1)

        return y_h

    def get_params(self):
        # Returns the current coefficients for tracking/saving
        return {'p1': self.p1.data.clone().cpu().numpy(),
                'p2': self.p2.data.clone().cpu().numpy(),
                'c': self.c.data.clone().cpu().numpy()}

    def set_params(self, params):
        # Sets the coefficients, used by MAML to update the model (e.g., to phi')
        self.p1.data.copy_(params['p1'])
        self.p2.data.copy_(params['p2'])
        self.c.data.copy_(params['c'])