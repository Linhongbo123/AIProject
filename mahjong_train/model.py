import torch
import torch.nn as nn
import torch.nn.functional as F


class MahjongModel(nn.Module):
    def __init__(self, tile_feat_depth=14, num_game_feats=24, num_tiles=34, num_actions=8):
        super(MahjongModel, self).__init__()
        hidden_channels = [64, 128]
        hidden_layers_size = [256,512]
        linear_length = hidden_channels[1] * num_tiles
        
        # 卷积网络处理牌面特征
        self.tile_net = nn.Sequential(
            nn.Conv1d(tile_feat_depth, hidden_channels[0], 3, stride=1, padding=1),
            nn.BatchNorm1d(hidden_channels[0]),
            nn.ReLU(),
            nn.Conv1d(hidden_channels[0], hidden_channels[1], 3, stride=1, padding=1),
            nn.BatchNorm1d(hidden_channels[1]),
            nn.ReLU(),
        )
        

        # 出牌决策网络
        self.play_decision_net = nn.Sequential(
            nn.Linear(num_game_feats + linear_length, hidden_layers_size[0]),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_layers_size[0], hidden_layers_size[1]),
            nn.ReLU(),
            nn.Linear(hidden_layers_size[1], num_tiles),
        )
        
        # 吃/杠牌选择网络
        self.claim_decision_net = nn.Sequential(
            nn.Linear(num_game_feats + linear_length, hidden_layers_size[0]),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_layers_size[0], num_tiles),
        )
        
        # 动作决策网络
        self.action_decision_net = nn.Sequential(
            nn.Linear(num_game_feats + linear_length, hidden_layers_size[1]),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_layers_size[1], num_actions),
        )

    def forward(self, tile_feats, game_feats, decide_which, mask=None):
        """
        Args:
            tile_feats: (batch, 14, 34) 牌面特征
            game_feats: (batch, 24) 游戏特征
            decide_which: 'play', 'claim', or 'action'
            mask: (batch, output_size) 可用动作mask
        """
        assert decide_which in ['play', 'claim', 'action']
        
        # 处理牌面特征
        # tile_feats = tile_feats.unsqueeze(1)
        tile_layer = self.tile_net(tile_feats)
        batch_size = tile_layer.shape[0]

        # 拼接特征
        linear_layer = torch.cat((tile_layer.view(batch_size, -1), game_feats), dim=1)
        
        # 根据决策类型选择网络
        if decide_which == 'play':
            logits = self.play_decision_net(linear_layer)
        elif decide_which == 'action':
            logits = self.action_decision_net(linear_layer)
        else:  # claim
            logits = self.claim_decision_net(linear_layer)
        

        if mask is not None:
            logits = self.mask_unavailable_actions(logits, mask)
        
        return logits

    def mask_unavailable_actions(self, result, valid_actions_tensor):
        replace_nan = torch.isnan(result)
        result_no_nan = result.masked_fill(mask=replace_nan, value=1e-9)
        masked_actions = result_no_nan * valid_actions_tensor
        return masked_actions
