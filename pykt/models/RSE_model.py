import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GCNConv(nn.Module):
    def __init__(self, in_dim, out_dim, p):
        super(GCNConv, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        self.w = nn.Parameter(torch.rand((in_dim, out_dim)))
        nn.init.xavier_uniform_(self.w)
        
        self.b = nn.Parameter(torch.rand((out_dim)))
        nn.init.zeros_(self.b)
        
        self.dropout = nn.Dropout(p=p)

    def forward(self, x, adj):  # adj Q*Q   x: 问题的语义embedding，num_q * hidden_size
        x = self.dropout(x)
        x = torch.matmul(x, self.w)
        x = torch.sparse.mm(adj.float(), x)
        x = x + self.b
        return x

class MLP_Predictor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP_Predictor, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size, bias=True),
            nn.BatchNorm1d(hidden_size),
            nn.PReLU(),
            nn.Linear(hidden_size, output_size, bias=True)
        )
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.reset_parameters()

    def forward(self, x):
        return self.net(x)

def loss_fn(x, y):
    x = F.normalize(x, dim=-1, p=2)
    y = F.normalize(y, dim=-1, p=2)
    return 2 - 2 * (x * y).sum(dim=-1)

def get_kc_embedding(last_kc, kc_emb, padding_idx=-1):
    batch_size, seq_len, max_concepts = last_kc.shape
    dim = kc_emb.size(1)
    
    # 创建mask来标识非填充位置
    mask = (last_kc != padding_idx)
    
    # 将填充位置的ID设为0，避免索引越界
    last_kc = last_kc.clamp(min=0)
    
    # 获取所有知识点的embedding
    flat_kc = last_kc.view(-1)
    flat_emb = F.embedding(flat_kc, kc_emb)
    
    # 恢复原始形状
    emb = flat_emb.view(batch_size, seq_len, max_concepts, dim)
    
    # 扩展mask维度以适配embedding维度
    mask = mask.unsqueeze(-1).expand(-1, -1, -1, dim)
    
    # 使用mask将填充位置设为0
    masked_emb = emb * mask.float()
    
    # 计算每个位置的非填充知识点数量
    concept_counts = mask.sum(dim=2, keepdim=True)
    
    # 避免除零错误
    concept_counts = concept_counts.clamp(min=1.0)
    
    # 计算平均值
    pooled_emb = masked_emb.sum(dim=2) / concept_counts.squeeze(2)
    
    # 去掉第一个维度
    pooled_emb = pooled_emb.squeeze(0)
    
    return pooled_emb

class BGRL(nn.Module):
    def __init__(self, d, p):
        super(BGRL, self).__init__()
        
        self.online_encoder = GCNConv(d, d, p)
        self.decoder = GCNConv(d, d, p)
        self.predictor = MLP_Predictor(d, d, d)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        
        # 冻结目标编码器的参数
        for param in self.target_encoder.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update_target_network(self, mm):
        for param_q, param_k in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            param_k.data.mul_(mm).add_(param_q.data, alpha=1. - mm)

    def forward(self, x, adj, perb=None):
        if perb is None:
            return x + self.online_encoder(x, adj), torch.tensor(0.0)
        
        x1, adj1 = x, copy.deepcopy(adj)
        x2, adj2 = x + perb, copy.deepcopy(adj)
        
        embed = x2 + self.online_encoder(x2, adj2)
        # embed = x1 + self.online_encoder(x1, adj1) # 用于消融实验
        
        online_x = self.online_encoder(x1, adj1)
        online_y = self.online_encoder(x2, adj2)
        
        with torch.no_grad():
            target_y = self.target_encoder(x1, adj1).detach()
            target_x = self.target_encoder(x2, adj2).detach()
        
        online_x = self.predictor(online_x)
        online_y = self.predictor(online_y)
        
        loss = (loss_fn(online_x, target_x) + loss_fn(online_y, target_y)).mean()
        
        return embed, loss

class RSE(nn.Module):
    def __init__(self, skill_max, positive_matrix, pro_max, d, p, dataset_name):
        super(RSE, self).__init__()
        
        self.d_model = d
        self.gcl = BGRL(d, p)
        self.gcn = GCNConv(d, d, p)
        
        # 问题嵌入和回答嵌入
        self.pro_embed = nn.Parameter(torch.ones((pro_max, d)))
        self.ans_embed = nn.Embedding(2, d)
        self.change = nn.Linear(1024, d)
        
        # 读取每个问题对应概念的张量
        file_path = f'../data/{dataset_name}/question_concept_map.npy'
        concept_map = torch.tensor(np.load(file_path)).unsqueeze(0)
        
        # 读取每个概念的词向量
        file_path = f'../KC_Text_change/data/kc_embeddings_{dataset_name}_bge.npy'
        concept_embedding = torch.tensor(np.load(file_path))
        pro_embedding_kc = get_kc_embedding(concept_map, concept_embedding)
        pro_embedding_kc = self.change(pro_embedding_kc)
        self.pro_embed = nn.Parameter(pro_embedding_kc * self.pro_embed)
        
        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Linear) or isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, last_pro, last_ans, next_pro, matrix, perb=None):
        # 通过对比学习模块生成问题嵌入和对比损失
        pro_embed, contrast_loss = self.gcl(self.pro_embed, matrix, perb)
        contrast_loss = 0.1 * contrast_loss
        
        # 获取上一个问题和下一个问题的嵌入
        last_pro_embed = F.embedding(last_pro, pro_embed)
        next_pro_embed = F.embedding(next_pro, pro_embed)
        
        # 获取回答的嵌入
        ans_embed = self.ans_embed(last_ans)
        
        X = last_pro_embed + ans_embed
        
        return X, next_pro_embed, contrast_loss

# 使用示例:
'''
# 1. 创建模型
model = RSE(...)

# 2. 将整个模型移到GPU
model = model.to(device)

# 3. 在训练循环中
for batch in dataloader:
    # 将输入数据移到GPU
    last_pro = last_pro.to(device)
    last_ans = last_ans.to(device)
    next_pro = next_pro.to(device)
    matrix = matrix.to(device)
    
    # 前向传播
    X, next_pro_embed, contrast_loss = model(last_pro, last_ans, next_pro, matrix)
'''