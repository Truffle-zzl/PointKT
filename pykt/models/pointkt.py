import torch
import os
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from .RSE_model import RSE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PointKT(nn.Module):
    """
    Example of multi-dimensional Hawkes-based knowledge tracing.
    Each embedding dimension has independent mu and beta; alpha is a matrix of shape [emb_size, emb_size].
    """
    def __init__(self, 
                num_q,     # Total number of questions
                num_c,     # Total number of skills   
                emb_size,
                dropout=0.1,
                emb_type='qid',
                base_intensity=0.1,   # Initial value for mu
                alpha_init_scale=0.01,# Initialization range for alpha matrix
                beta_init=1.0,        # Initial value for beta
                learnable_hawkes=True,
                emb_path="", preain_trdim=768, dropout_rse=0.2,
                step_size=3e-2, step_m=3, grad_clip=15.0, mm=0.99):
        """
        Args:
            num_c: Total number of questions/skills
            emb_size: Dimension of embedding
            dropout: Dropout probability
            emb_type: 'qid' ...
            base_intensity: Initial scalar for multi-dimensional mu, used to initialize vector mu
            alpha_init_scale: Scaling factor for initializing alpha matrix
            beta_init: Initial scalar for beta, used to initialize vector beta
            learnable_hawkes: Whether the parameters of Hawkes process are learnable
        """
        super().__init__()
        self.model_name = "pointkt"
        self.num_c = num_c
        self.num_q = num_q
        self.emb_size = emb_size
        self.hidden_size = emb_size  # Simplify by setting hidden_size = emb_size

        self.emb_type = emb_type
        self.dropout = dropout 
        
        matrix = None 
        dataset_name = None
        if self.emb_type.find('as09')!=-1:
            pre_load_gcn = "../data/assist2009/ques_skill_gcn_adj.pt"
            matrix = torch.load(pre_load_gcn)
            if not matrix.is_sparse:
                matrix = matrix.to_sparse()
            
            dataset_name = 'assist2009'

        elif self.emb_type.find('ni34')!=-1:
            pre_load_gcn = "../data/nips_task34/ques_skill_gcn_adj.pt"
            matrix = torch.load(pre_load_gcn)
            if not matrix.is_sparse:
                matrix = matrix.to_sparse()

            dataset_name = 'nips_task34'

        elif self.emb_type.find('al05')!=-1:
            pre_load_gcn = "../data/algebra2005/ques_skill_gcn_adj.pt"
            matrix = torch.load(pre_load_gcn)
            if not matrix.is_sparse:
                matrix = matrix.to_sparse()

            dataset_name = 'algebra2005'

        elif self.emb_type.find('bd06')!=-1:
            pre_load_gcn = "../data/bridge2algebra2006/ques_skill_gcn_adj.pt"
            matrix = torch.load(pre_load_gcn)
            if not matrix.is_sparse:
                matrix = matrix.to_sparse()
            
            dataset_name = 'bridge2algebra2006'

        elif self.emb_type.find('py')!=-1:
            pre_load_gcn = "../data/peiyou/ques_skill_gcn_adj.pt"
            matrix = torch.load(pre_load_gcn)
            if not matrix.is_sparse:
                matrix = matrix.to_sparse()

            dataset_name = 'peiyou'

        self.matrix = matrix.to(device)  # 确保问题-技能矩阵在 device 上

        '''
        RSE  模型初始化的一些参数
        def __init__(self, skill_max, positive_matrix, pro_max, d, p):
        '''

        positive_matrix = self.matrix
        pro_max = self.num_q
        d = self.emb_size
        p = dropout_rse

        self.rse = RSE(self.num_c, positive_matrix, pro_max, d, p, dataset_name).to(device)

        # Multi-dimensional Hawkes parameters
        # 1) mu: Shape [emb_size], each embedding dimension has a base intensity
        self.mu = nn.Parameter(
            torch.full((self.emb_size,), base_intensity, device=device), 
            requires_grad=learnable_hawkes
        )
        # 2) alpha: Matrix of shape [emb_size, emb_size], representing mutual excitation between dimensions
        #    Initial values are set small (e.g., around 0.01) to prevent exploding gradients during early training
        
        alpha_init = torch.randn(self.emb_size, self.emb_size, device=device) * alpha_init_scale
        self.alpha = nn.Parameter(alpha_init, requires_grad=learnable_hawkes)
        # 3) beta: Shape [emb_size], each dimension has independent decay
        self.beta = nn.Parameter(
            torch.full((self.emb_size,), beta_init, device=device),
            requires_grad=learnable_hawkes
        )
        
        
        self.out_layer = nn.Sequential(
            nn.Linear(2 * d, d).to(device),
            nn.ReLU().to(device),
            nn.Dropout(p=self.dropout).to(device),
            nn.Linear(d, 1).to(device)
        ).to(device)        

    def forward(self, last_pro, last_ans, next_pro, perb=None, smask=None):
        """
        Args:
            last_pro: [batch_size, seq_len]
            last_ans: [batch_size, seq_len]
            last_skill: [batch_size, seq_len]
            next_pro: [batch_size, seq_len]
            next_skill: [batch_size, seq_len]
            perb: Perturbation tensor (optional)
        Returns:
            y: [batch_size, seq_len]
            contrast_loss: Loss value
        """
        
        # 将输入移动到设备
        last_pro = last_pro.to(device)
        last_ans = last_ans.to(device)
        next_pro = next_pro.to(device)
        if perb is not None:
            perb = perb.to(device)
        # 调用 RSE 的 forward 方法
        # xemb是包含responses的，next_xemb是不包含交互的
        xemb, next_xemb, contrast_loss = self.rse(
            last_pro, last_ans, next_pro, self.matrix, perb
        ) 
        xemb = xemb.to(device)
        next_xemb = next_xemb.to(device)
        contrast_loss = contrast_loss.to(device)

        batch_size, seq_len, _ = xemb.shape
        h = torch.zeros(batch_size, seq_len, self.hidden_size, device=device)

        # T: Stores the "history decay accumulation vector", shape [batch_size, emb_size]
        T = torch.zeros(batch_size, self.emb_size, device=device)
        

        for i in range(seq_len):
            current_emb = xemb[:, i, :].to(device)  # [batch_size, emb_size]

            # Compute the hidden state h_i at step i
            # h_i = xemb_i + mu + T_(i-1)
            
            h[:, i, :] = current_emb + self.mu + T

            # Recursive update of T
            #   T_i = (T_{i-1} * exp(-beta)) + (current_emb @ alpha^T)
            # Note: T_{i-1} and beta are [batch_size, emb_size] & [emb_size]
            
            
            T = T * torch.exp(-self.beta)  # element-wise operation with shape broadcasting
            # current_emb @ alpha^T => [batch_size, emb_size]
            T = T + torch.matmul(current_emb, self.alpha.transpose(0, 1))
            
            
        y = torch.sigmoid(self.out_layer(torch.cat([h, next_xemb], dim=-1).to(device))).squeeze(-1)
        
        return y, contrast_loss.to(device)





