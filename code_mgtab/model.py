import torch
from torch import nn
from torch_geometric.nn import RGCNConv, GCNConv, HGTConv, GATConv, SAGEConv
import torch.nn.functional as F
from layer import SimpleHGN, RGTLayer


# ================= 替代模型 (Substitute Model) =================
class oriRGCN(nn.Module):
    def __init__(self, des_size=768, tweet_size=768, num_prop_size=5, cat_prop_size=3,
                 embedding_dimension=128, dropout=0.3):
        super(oriRGCN, self).__init__()
        self.dropout = dropout

        part_dim = int(embedding_dimension / 4)
        self.linear_relu_des = nn.Sequential(nn.Linear(des_size, part_dim), nn.LeakyReLU())
        self.linear_relu_tweet = nn.Sequential(nn.Linear(tweet_size, part_dim), nn.LeakyReLU())
        self.linear_relu_num_prop = nn.Sequential(nn.Linear(num_prop_size, part_dim), nn.LeakyReLU())
        self.linear_relu_cat_prop = nn.Sequential(nn.Linear(cat_prop_size, part_dim), nn.LeakyReLU())

        self.rgcn1 = RGCNConv(embedding_dimension, embedding_dimension, num_relations=2, bias=False)
        self.rgcn2 = RGCNConv(embedding_dimension, 2, num_relations=2, bias=False)

        self.act = nn.LeakyReLU()
        self.drop_layer = nn.Dropout(p=dropout)

    def forward(self, des, tweet, num_prop, cat_prop, edge_index, edge_type):
        d = self.linear_relu_des(des)
        t = self.linear_relu_tweet(tweet)
        n = self.linear_relu_num_prop(num_prop)
        c = self.linear_relu_cat_prop(cat_prop)
        x = torch.cat((d, t, n, c), dim=1)
        return self.forward_classifier(x, edge_index, edge_type)

    def forward_classifier(self, x, edge_index, edge_type):
        x = self.rgcn1(x, edge_index, edge_type)
        x = self.act(x)
        x = self.drop_layer(x)
        x = self.rgcn2(x, edge_index, edge_type)
        return x


# ================= 辅助模块 =================
class encoder(nn.Module):
    def __init__(self, des_size=768, tweet_size=768, num_prop_size=5, cat_prop_size=3, embedding_dimension=128):
        super(encoder, self).__init__()
        part_dim = int(embedding_dimension / 4)
        self.linear_relu_des = nn.Sequential(nn.Linear(des_size, part_dim), nn.LeakyReLU())
        self.linear_relu_tweet = nn.Sequential(nn.Linear(tweet_size, part_dim), nn.LeakyReLU())
        self.linear_relu_num_prop = nn.Sequential(nn.Linear(num_prop_size, part_dim), nn.LeakyReLU())
        self.linear_relu_cat_prop = nn.Sequential(nn.Linear(cat_prop_size, part_dim), nn.LeakyReLU())

    def forward(self, des, tweet, num_prop, cat_prop):
        d = self.linear_relu_des(des)
        t = self.linear_relu_tweet(tweet)
        n = self.linear_relu_num_prop(num_prop)
        c = self.linear_relu_cat_prop(cat_prop)
        return torch.cat((d, t, n, c), dim=1)


class num_decoder(nn.Module):
    def __init__(self, output_dim=5):
        super(num_decoder, self).__init__()
        self.linear_output_1 = nn.Sequential(nn.Linear(32, 32), nn.LeakyReLU())
        self.linear_output_2 = nn.Sequential(nn.Linear(32, 32), nn.LeakyReLU())
        self.linear_output_3 = nn.Sequential(nn.Linear(32, output_dim))

    def forward(self, x):
        return self.linear_output_3(self.linear_output_2(self.linear_output_1(x)))


class cat_decoder(nn.Module):
    def __init__(self, output_dim=3):
        super(cat_decoder, self).__init__()
        self.linear_output_1 = nn.Sequential(nn.Linear(32, 32), nn.LeakyReLU())
        self.linear_output_2 = nn.Sequential(nn.Linear(32, 32), nn.LeakyReLU())
        self.linear_output_3 = nn.Sequential(nn.Linear(32, output_dim))

    def forward(self, x):
        return self.linear_output_3(self.linear_output_2(self.linear_output_1(x)))


class RGCN_weight(nn.Module):
    def __init__(self):
        super(RGCN_weight, self).__init__()
        self.linear_output = nn.Linear(256, 128)

    def forward(self, x):
        return self.linear_output(x)


# ================= 受害者模型 (Victim Models) =================

# 1. GCN
class BotGCN(nn.Module):
    def __init__(self, hidden_dim=128, des_size=768, tweet_size=768, num_prop_size=5, cat_prop_size=3, dropout=0.3):
        super(BotGCN, self).__init__()
        self.linear_relu_des = nn.Sequential(nn.Linear(des_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_tweet = nn.Sequential(nn.Linear(tweet_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_num_prop = nn.Sequential(nn.Linear(num_prop_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_cat_prop = nn.Sequential(nn.Linear(cat_prop_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_input = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU())
        self.linear_relu_output1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU())
        self.linear_output2 = nn.Linear(hidden_dim, 2)
        self.gcn1 = GCNConv(hidden_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, des, tweet, num_prop, cat_prop, edge_index, edge_type=None):
        d = self.linear_relu_des(des)
        t = self.linear_relu_tweet(tweet)
        n = self.linear_relu_num_prop(num_prop)
        c = self.linear_relu_cat_prop(cat_prop)
        x = torch.cat((d, t, n, c), dim=1)
        x = self.dropout(x)
        x = self.linear_relu_input(x)
        x = self.gcn1(x, edge_index)
        x = self.dropout(x)
        x = self.gcn2(x, edge_index)
        x = self.linear_relu_output1(x)
        x = self.linear_output2(x)
        return x


# 2. GAT (Modified for Attention Attack)
class BotGAT(nn.Module):
    def __init__(self, hidden_dim=128, des_size=768, tweet_size=768, num_prop_size=5, cat_prop_size=3, dropout=0.3,
                 heads=4):
        super(BotGAT, self).__init__()
        self.linear_relu_des = nn.Sequential(nn.Linear(des_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_tweet = nn.Sequential(nn.Linear(tweet_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_num_prop = nn.Sequential(nn.Linear(num_prop_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_cat_prop = nn.Sequential(nn.Linear(cat_prop_size, hidden_dim // 4), nn.LeakyReLU())

        self.linear_relu_input = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU())

        self.gat1 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)

        self.linear_relu_output1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU())
        self.linear_output2 = nn.Linear(hidden_dim, 2)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, des, tweet, num_prop, cat_prop, edge_index, edge_type=None, return_att=False):
        d = self.linear_relu_des(des)
        t = self.linear_relu_tweet(tweet)
        n = self.linear_relu_num_prop(num_prop)
        c = self.linear_relu_cat_prop(cat_prop)
        x = torch.cat((d, t, n, c), dim=1)
        return self.forward_gnn(x, edge_index, edge_type, return_att)

    def forward_gnn(self, x, edge_index, edge_type=None, return_att=False):
        # 接收 Embedding 输入，支持 Attention 梯度攻击
        x = self.dropout(x)
        x = self.linear_relu_input(x)

        if return_att:
            # 返回第一层的 Attention 权重
            out, (att_edge_index, att_val) = self.gat1(x, edge_index, return_attention_weights=True)
            return att_edge_index, att_val

        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = self.dropout(x)
        x = self.gat2(x, edge_index)
        x = self.linear_relu_output1(x)
        x = self.linear_output2(x)
        return x


# 3. SAGE
class BotSAGE(nn.Module):
    def __init__(self, hidden_dim=128, des_size=768, tweet_size=768, num_prop_size=5, cat_prop_size=3, dropout=0.3):
        super(BotSAGE, self).__init__()
        self.linear_relu_des = nn.Sequential(nn.Linear(des_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_tweet = nn.Sequential(nn.Linear(tweet_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_num_prop = nn.Sequential(nn.Linear(num_prop_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_cat_prop = nn.Sequential(nn.Linear(cat_prop_size, hidden_dim // 4), nn.LeakyReLU())
        self.linear_relu_input = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU())
        self.sage1 = SAGEConv(hidden_dim, hidden_dim)
        self.sage2 = SAGEConv(hidden_dim, hidden_dim)
        self.linear_relu_output1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LeakyReLU())
        self.linear_output2 = nn.Linear(hidden_dim, 2)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, des, tweet, num_prop, cat_prop, edge_index, edge_type=None):
        d = self.linear_relu_des(des)
        t = self.linear_relu_tweet(tweet)
        n = self.linear_relu_num_prop(num_prop)
        c = self.linear_relu_cat_prop(cat_prop)
        x = torch.cat((d, t, n, c), dim=1)
        x = self.dropout(x)
        x = self.linear_relu_input(x)
        x = self.sage1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.sage2(x, edge_index)
        x = self.linear_relu_output1(x)
        x = self.linear_output2(x)
        return x


# 4. HGT
class HGTDetector(nn.Module):
    def __init__(self, numeric_num=5, cat_num=3, linear_channels=128, tweet_channel=768, des_channel=768,
                 out_channel=128, dropout=0.5):
        super(HGTDetector, self).__init__()
        self.in_linear_numeric = nn.Linear(numeric_num, int(linear_channels / 4), bias=True)
        self.in_linear_bool = nn.Linear(cat_num, int(linear_channels / 4), bias=True)
        self.in_linear_tweet = nn.Linear(tweet_channel, int(linear_channels / 4), bias=True)
        self.in_linear_des = nn.Linear(des_channel, int(linear_channels / 4), bias=True)
        self.linear1 = nn.Linear(linear_channels, linear_channels)
        self.HGT_layer1 = HGTConv(in_channels=linear_channels, out_channels=linear_channels,
                                  metadata=(['user'], [('user', 'follower', 'user'), ('user', 'following', 'user')]))
        self.HGT_layer2 = HGTConv(in_channels=linear_channels, out_channels=linear_channels,
                                  metadata=(['user'], [('user', 'follower', 'user'), ('user', 'following', 'user')]))
        self.out1 = torch.nn.Linear(out_channel, 64)
        self.out2 = torch.nn.Linear(64, 2)
        self.drop = nn.Dropout(dropout)
        self.ReLU = nn.LeakyReLU()

    def forward(self, des_features, tweet_features, prop_features, cat_features, edge_index, edge_type):
        following_edge_index = edge_index[:, edge_type == 0]
        follower_edge_index = edge_index[:, edge_type == 1]
        user_features_numeric = self.drop(self.ReLU(self.in_linear_numeric(prop_features)))
        user_features_bool = self.drop(self.ReLU(self.in_linear_bool(cat_features)))
        user_features_tweet = self.drop(self.ReLU(self.in_linear_tweet(tweet_features)))
        user_features_des = self.drop(self.ReLU(self.in_linear_des(des_features)))
        user_features = torch.cat((user_features_numeric, user_features_bool, user_features_tweet, user_features_des),
                                  dim=1)
        user_features = self.drop(self.ReLU(self.linear1(user_features)))
        x_dict = {"user": user_features}
        edge_index_dict = {('user', 'follower', 'user'): follower_edge_index,
                           ('user', 'following', 'user'): following_edge_index}
        x_dict = self.HGT_layer1(x_dict, edge_index_dict)
        x_dict = self.HGT_layer2(x_dict, edge_index_dict)
        user_features = self.drop(self.ReLU(self.out1(x_dict["user"])))
        pred = self.out2(user_features)
        return pred


# 5. SimpleHGN
class SHGNDetector(nn.Module):
    def __init__(self, numeric_num=5, cat_num=3, linear_channels=128, tweet_channel=768, des_channel=768,
                 out_channel=128, rel_dim=100, beta=0.05, dropout=0.5):
        super(SHGNDetector, self).__init__()
        self.in_linear_numeric = nn.Linear(numeric_num, int(linear_channels / 4), bias=True)
        self.in_linear_bool = nn.Linear(cat_num, int(linear_channels / 4), bias=True)
        self.in_linear_tweet = nn.Linear(tweet_channel, int(linear_channels / 4), bias=True)
        self.in_linear_des = nn.Linear(des_channel, int(linear_channels / 4), bias=True)
        self.linear1 = nn.Linear(linear_channels, linear_channels)
        self.HGN_layer1 = SimpleHGN(num_edge_type=2, in_channels=linear_channels, out_channels=out_channel,
                                    rel_dim=rel_dim, beta=beta)
        self.HGN_layer2 = SimpleHGN(num_edge_type=2, in_channels=linear_channels, out_channels=out_channel,
                                    rel_dim=rel_dim, beta=beta, final_layer=True)
        self.out1 = torch.nn.Linear(out_channel, 64)
        self.out2 = torch.nn.Linear(64, 2)
        self.drop = nn.Dropout(dropout)
        self.ReLU = nn.LeakyReLU()

    def forward(self, des_features, tweet_features, prop_features, cat_features, edge_index, edge_type):
        user_features_numeric = self.drop(self.ReLU(self.in_linear_numeric(prop_features)))
        user_features_bool = self.drop(self.ReLU(self.in_linear_bool(cat_features)))
        user_features_tweet = self.drop(self.ReLU(self.in_linear_tweet(tweet_features)))
        user_features_des = self.drop(self.ReLU(self.in_linear_des(des_features)))
        user_features = torch.cat((user_features_numeric, user_features_bool, user_features_tweet, user_features_des),
                                  dim=1)
        user_features = self.drop(self.ReLU(self.linear1(user_features)))
        user_features, alpha = self.HGN_layer1(user_features, edge_index, edge_type)
        user_features, _ = self.HGN_layer2(user_features, edge_index, edge_type, alpha)
        user_features = self.drop(self.ReLU(self.out1(user_features)))
        pred = self.out2(user_features)
        return pred


# 6. R-GCN
class BotRGCN(nn.Module):
    def __init__(self, des_size=768, tweet_size=768, num_prop_size=5, cat_prop_size=3, embedding_dimension=128,
                 dropout=0.3):
        super(BotRGCN, self).__init__()
        self.dropout = dropout
        part_dim = int(embedding_dimension / 4)
        self.linear_relu_des = nn.Sequential(nn.Linear(des_size, part_dim), nn.LeakyReLU())
        self.linear_relu_tweet = nn.Sequential(nn.Linear(tweet_size, part_dim), nn.LeakyReLU())
        self.linear_relu_num_prop = nn.Sequential(nn.Linear(num_prop_size, part_dim), nn.LeakyReLU())
        self.linear_relu_cat_prop = nn.Sequential(nn.Linear(cat_prop_size, part_dim), nn.LeakyReLU())
        self.linear_relu_input = nn.Sequential(nn.Linear(embedding_dimension, embedding_dimension), nn.LeakyReLU())
        self.rgcn = RGCNConv(embedding_dimension, embedding_dimension, num_relations=2)
        self.linear_relu_output1 = nn.Sequential(nn.Linear(embedding_dimension, embedding_dimension), nn.LeakyReLU())
        self.linear_output2 = nn.Linear(embedding_dimension, 2)

    def forward(self, des, tweet, num_prop, cat_prop, edge_index, edge_type):
        d = self.linear_relu_des(des)
        t = self.linear_relu_tweet(tweet)
        n = self.linear_relu_num_prop(num_prop)
        c = self.linear_relu_cat_prop(cat_prop)
        x = torch.cat((d, t, n, c), dim=1)
        x = self.linear_relu_input(x)
        x = self.rgcn(x, edge_index, edge_type)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.rgcn(x, edge_index, edge_type)
        x = self.linear_relu_output1(x)
        x = self.linear_output2(x)
        return x


# 7. RGT
class BotRGT(nn.Module):
    def __init__(self, numeric_num=5, cat_num=3, linear_channels=128, tweet_channel=768, des_channel=768,
                 out_channel=128, dropout=0.5, trans_head=8, semantic_head=8):
        super(BotRGT, self).__init__()
        self.in_linear_numeric = nn.Linear(numeric_num, int(linear_channels / 4), bias=True)
        self.in_linear_bool = nn.Linear(cat_num, int(linear_channels / 4), bias=True)
        self.in_linear_tweet = nn.Linear(tweet_channel, int(linear_channels / 4), bias=True)
        self.in_linear_des = nn.Linear(des_channel, int(linear_channels / 4), bias=True)
        self.linear1 = nn.Linear(linear_channels, linear_channels)
        self.RGT_layer1 = RGTLayer(num_edge_type=2, in_channel=linear_channels, out_channel=out_channel,
                                   trans_heads=trans_head, semantic_head=semantic_head, dropout=dropout)
        self.RGT_layer2 = RGTLayer(num_edge_type=2, in_channel=linear_channels, out_channel=out_channel,
                                   trans_heads=trans_head, semantic_head=semantic_head, dropout=dropout)
        self.out1 = torch.nn.Linear(out_channel, 64)
        self.out2 = torch.nn.Linear(64, 2)
        self.drop = nn.Dropout(dropout)
        self.ReLU = nn.LeakyReLU()

    def forward(self, des_features, tweet_features, prop_features, cat_features, edge_index, edge_type):
        user_features_numeric = self.drop(self.ReLU(self.in_linear_numeric(prop_features)))
        user_features_bool = self.drop(self.ReLU(self.in_linear_bool(cat_features)))
        user_features_tweet = self.drop(self.ReLU(self.in_linear_tweet(tweet_features)))
        user_features_des = self.drop(self.ReLU(self.in_linear_des(des_features)))
        user_features = torch.cat((user_features_numeric, user_features_bool, user_features_tweet, user_features_des),
                                  dim=1)
        user_features = self.drop(self.ReLU(self.linear1(user_features)))
        user_features = self.ReLU(self.RGT_layer1(user_features, edge_index, edge_type))
        user_features = self.ReLU(self.RGT_layer2(user_features, edge_index, edge_type))
        user_features = self.drop(self.ReLU(self.out1(user_features)))
        pred = self.out2(user_features)
        return pred
