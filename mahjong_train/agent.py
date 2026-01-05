"""
Botzone 麻将 AI Agent
用于与 Botzone 平台交互，加载训练好的模型进行在线对局
"""

import torch
import numpy as np
import json
import sys
from enum import Enum
from MahjongGB import MahjongFanCalculator
from model import MahjongModel


class requests(Enum):
    initialHand = 1
    drawCard = 2
    DRAW = 4
    PLAY = 5
    PENG = 6
    CHI = 7
    GANG = 8
    BUGANG = 9
    MINGGANG = 10
    ANGANG = 11


class responses(Enum):
    PASS = 0
    PLAY = 1
    HU = 2
    MINGGANG = 3
    ANGANG = 4
    BUGANG = 5
    PENG = 6
    CHI = 7
    need_cards = [0, 1, 0, 0, 1, 1, 0, 1]


class tiles(Enum):
    # 饼万条
    B = 0
    W = 9
    T = 18
    # 风
    F = 27
    # 箭牌
    J = 31


class MahjongAgent:
    def __init__(self, model_path):
        """
        初始化 Botzone Agent
        Args:
            model_path: 训练好的模型路径
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载模型
        self.model = MahjongModel(
            tile_feat_depth=14,
            num_game_feats=24,
            num_tiles=34,
            num_actions=8
        ).to(self.device)
        
        # 加载模型权重
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint['model'])
        
        self.model.eval()
        
        # 游戏状态
        self.total_tiles = 34
        self.total_actions = 8
        self.reset()
    
    def reset(self):
        """重置游戏状态"""
        self.hand_tile = np.zeros(self.total_tiles, dtype=int)
        self.history_tile = np.zeros(self.total_tiles, dtype=int)
        self.history_play = np.zeros((4, self.total_tiles), dtype=int)
        self.claim_on_table = np.zeros((4, self.total_tiles), dtype=int)
        self.hand_fixed = self.claim_on_table[0]
        self.last_play_tile = np.zeros(4, dtype=int)
        self.angang = np.zeros(4, dtype=int)
        self.hand_fixed_data = []
        self.turnID = 0
        self.tile_count = [21, 21, 21, 21]
        self.myPlayerID = 0
        self.quan = 0
        self.prev_request = ''
        self.angang_tile = ''
    
    def run(self):
        """主循环：接收 Botzone 输入并返回决策"""
        while True:
            if self.turnID == 0:
                # 第一轮：接收 JSON 输入
                inputJSON = json.loads(input())
                request = inputJSON['requests'][0].split(' ')
            else:
                # 后续轮次：接收字符串输入
                request = input().split(' ')
            
            # 处理请求并生成响应
            response = self.step(request)
            
            # 输出响应
            print(json.dumps({"response": response}))
            print('>>>BOTZONE_REQUEST_KEEP_RUNNING<<<')
            sys.stdout.flush()
    
    def step(self, request):
        """
        处理一步决策
        Args:
            request: Botzone 请求列表
        Returns:
            response: 决策字符串
        """
        request = self.update_hand_history(request)
        
        # 前两轮不做决策
        if self.turnID <= 1:
            response = 'PASS'
        else:
            # 获取可用动作
            available_action_mask, available_tile_mask = self.update_available_action_mask(request)
            
            # 构建特征
            tile_feats = self.build_input(
                self.hand_tile, self.history_tile, self.history_play,
                self.claim_on_table, self.last_play_tile
            )
            game_feats = np.concatenate((
                self.angang[1:], 
                available_action_mask,
                [self.hand_tile.sum()], 
                *np.eye(4)[[self.quan, self.myPlayerID]], 
                self.tile_count
            ))
            
            # 使用模型决策
            with torch.no_grad():
                # 1. 决策动作类型
                action_logits = self.model(
                    torch.FloatTensor([tile_feats]).to(self.device),
                    torch.FloatTensor([game_feats]).to(self.device),
                    'action',
                    torch.FloatTensor([available_action_mask]).to(self.device)
                )
                action = self.make_decision(action_logits)
                
                tiles_selected = []
                
                # 2. 如果需要选择牌（吃/杠）
                if responses(action) in [responses.CHI, responses.ANGANG, responses.BUGANG]:
                    tile_logits = self.model(
                        torch.FloatTensor([tile_feats]).to(self.device),
                        torch.FloatTensor([game_feats]).to(self.device),
                        'claim',
                        torch.FloatTensor([available_tile_mask[action]]).to(self.device)
                    )
                    tile_ind = self.make_decision(tile_logits)
                    tiles_selected.append(tile_ind)
                
                # 3. 如果需要打牌（出牌/吃/碰后）
                if responses(action) in [responses.PLAY, responses.CHI, responses.PENG]:
                    if responses(action) == responses.PLAY:
                        tile_mask = available_tile_mask[action]
                    else:
                        # 模拟吃/碰后的状态
                        if responses(action) == responses.CHI:
                            chi_peng_ind = tiles_selected[0]
                        else:
                            chi_peng_ind = self.getTileInd(request[-1])
                        tile_feats, game_feats, tile_mask = self.simulate_chi_peng(
                            request, responses(action), chi_peng_ind, only_feature=True
                        )
                    
                    tile_logits = self.model(
                        torch.FloatTensor([tile_feats]).to(self.device),
                        torch.FloatTensor([game_feats]).to(self.device),
                        'play',
                        torch.FloatTensor([tile_mask]).to(self.device)
                    )
                    tile_ind = self.make_decision(tile_logits)
                    tiles_selected.append(tile_ind)
                
                # 构建输出
                response = self.build_output(responses(action), tiles_selected)
                
                # 记录暗杠牌（用于后续状态更新）
                if responses(action) == responses.ANGANG:
                    self.angang_tile = self.getTileName(tiles_selected[0])
        
        self.prev_request = request
        self.turnID += 1
        return response
    
    def make_decision(self, logits):
        """根据 logits 选择最优动作"""
        vals = logits.data.cpu().numpy()[0]
        max_val = -1000000
        decision = 0
        for i, val in enumerate(vals):
            if val > max_val:
                max_val = val
                decision = i
        return decision
    
    def build_input(self, my_free, history, play_history, on_table, last_play):
        """构建模型输入特征"""
        temp = np.array([my_free, 4 - history])
        one_hot_last_play = np.eye(self.total_tiles)[last_play]
        tile_feats = np.concatenate((temp, on_table, play_history, one_hot_last_play))
        return tile_feats
    
    def simulate_chi_peng(self, request, response, chi_peng_ind, only_feature=False):
        """模拟吃/碰后的状态"""
        last_tile_played = self.getTileInd(request[-1])
        available_tile_play_mask = np.zeros(self.total_tiles, dtype=int)
        hand_tile, claim_on_table = self.hand_tile.copy(), self.claim_on_table.copy()
        
        if response == responses.CHI:
            hand_tile[chi_peng_ind - 1:chi_peng_ind + 2] -= 1
            hand_tile[last_tile_played] += 1
            claim_on_table[0][chi_peng_ind - 1:chi_peng_ind + 2] += 1
            is_chi = True
        else:  # PENG
            chi_peng_ind = last_tile_played
            hand_tile[last_tile_played] -= 2
            claim_on_table[0][last_tile_played] += 3
            is_chi = False
        
        self.update_available_tile_mask(
            available_tile_play_mask, responses.PLAY, last_tile_played,
            chi_peng_ind=chi_peng_ind, is_chi=is_chi
        )
        tile_feats = self.build_input(hand_tile, self.history_tile, self.history_play, 
                                     claim_on_table, self.last_play_tile)
        
        if only_feature:
            action_mask = np.zeros(self.total_actions, dtype=int)
            action_mask[responses.PLAY.value] = 1
            game_feats = np.concatenate((
                self.angang[1:], action_mask, [hand_tile.sum()], 
                *np.eye(4)[[self.quan, self.myPlayerID]], self.tile_count
            ))
            return tile_feats, game_feats, available_tile_play_mask
    
    def update_available_action_mask(self, request):
        """更新可用动作 mask"""
        available_action_mask = np.zeros(self.total_actions, dtype=int)
        available_tile_mask = np.zeros((self.total_actions, self.total_tiles), dtype=int)
        requestID = int(request[0])
        playerID = int(request[1])
        myPlayerID = self.myPlayerID
        
        try:
            last_tile = request[-1]
            last_tile_ind = self.getTileInd(last_tile)
        except:
            last_tile = ''
            last_tile_ind = 0
        
        # 摸牌回合
        if requests(requestID) == requests.drawCard:
            for response in [responses.PLAY, responses.ANGANG, responses.BUGANG]:
                # 牌墙无牌不能杠
                if self.tile_count[self.myPlayerID] == 0 and response in [responses.ANGANG, responses.BUGANG]:
                    continue
                self.update_available_tile_mask(available_tile_mask[response.value], response, last_tile_ind)
                if available_tile_mask[response.value].sum() > 0:
                    available_action_mask[response.value] = 1
            
            # 判断是否可以胡牌
            if requests(int(self.prev_request[0])) in [requests.ANGANG, requests.BUGANG]:
                isHu = self.judgeHu(last_tile, playerID, True)
            else:
                isHu = self.judgeHu(last_tile, playerID, False)
            if isHu >= 8:
                available_action_mask[responses.HU.value] = 1
        else:
            available_action_mask[responses.PASS.value] = 1
            
            # 别人出牌
            if requests(requestID) in [requests.PENG, requests.CHI, requests.PLAY]:
                if playerID != myPlayerID:
                    for response in [responses.PENG, responses.MINGGANG, responses.CHI]:
                        if response == responses.CHI and (self.myPlayerID - playerID) % 4 != 1:
                            continue
                        if self.tile_count[(playerID + 1) % 4] == 0:
                            continue
                        self.update_available_tile_mask(available_tile_mask[response.value], response, last_tile_ind)
                        if available_tile_mask[response.value].sum() > 0:
                            available_action_mask[response.value] = 1
                    
                    isHu = self.judgeHu(last_tile, playerID, False, dianPao=True)
                    if isHu >= 8:
                        available_action_mask[responses.HU.value] = 1
            
            # 抢杠胡
            if requests(requestID) == requests.BUGANG and playerID != myPlayerID:
                isHu = self.judgeHu(last_tile, playerID, True, dianPao=True)
                if isHu >= 8:
                    available_action_mask[responses.HU.value] = 1
        
        return available_action_mask, available_tile_mask
    
    def update_available_tile_mask(self, available_tile_mask, response, last_tile_ind, chi_peng_ind=None, is_chi=False):
        """更新可用牌 mask"""
        if response == responses.PLAY:
            if chi_peng_ind is None:
                for i, tile_num in enumerate(self.hand_tile):
                    if tile_num > 0:
                        available_tile_mask[i] = 1
            else:
                if is_chi:
                    for i, tile_num in enumerate(self.hand_tile):
                        if i in [chi_peng_ind - 1, chi_peng_ind, chi_peng_ind + 1] and i != last_tile_ind:
                            if tile_num > 1:
                                available_tile_mask[i] = 1
                        elif tile_num > 0:
                            available_tile_mask[i] = 1
                else:
                    for i, tile_num in enumerate(self.hand_tile):
                        if i == chi_peng_ind:
                            if tile_num > 2:
                                available_tile_mask[i] = 1
                        elif tile_num > 0:
                            available_tile_mask[i] = 1
        elif response == responses.PENG:
            if self.hand_tile[last_tile_ind] >= 2:
                available_tile_mask[last_tile_ind] = 1
        elif response == responses.CHI:
            if last_tile_ind < tiles.F.value:
                tile_name = self.getTileName(last_tile_ind)
                tile_number = int(tile_name[1])
                for i in [-1, 0, 1]:
                    middle_tile = tile_number + i
                    if middle_tile >= 2 and middle_tile <= 8:
                        can_chi = True
                        for tile in range(last_tile_ind + i - 1, last_tile_ind + i + 2):
                            if tile != last_tile_ind and self.hand_tile[tile] == 0:
                                can_chi = False
                        if can_chi:
                            available_tile_mask[last_tile_ind + i] = 1
        elif response == responses.ANGANG:
            for tile in range(len(self.hand_tile)):
                if self.hand_tile[tile] == 4:
                    available_tile_mask[tile] = 1
        elif response == responses.MINGGANG:
            if self.hand_tile[last_tile_ind] == 3:
                available_tile_mask[last_tile_ind] = 1
        elif response == responses.BUGANG:
            for tile in range(len(self.hand_tile)):
                if self.hand_fixed[tile] == 3 and self.hand_tile[tile] == 1:
                    for tile_combo in self.hand_fixed_data:
                        if tile_combo[1] == self.getTileName(tile) and tile_combo[0] == 'PENG':
                            available_tile_mask[tile] = 1
        else:
            available_tile_mask[last_tile_ind] = 1
        return available_tile_mask
    
    def judgeHu(self, last_tile, playerID, isGANG, dianPao=False):
        """判断是否可以胡牌"""
        hand = []
        for ind, tilecnt in enumerate(self.hand_tile):
            for _ in range(tilecnt):
                hand.append(self.getTileName(ind))
        
        if self.history_tile[self.getTileInd(last_tile)] == 4:
            isJUEZHANG = True
        else:
            isJUEZHANG = False
        
        if self.tile_count[(playerID + 1) % 4] == 0:
            isLAST = True
        else:
            isLAST = False
        
        if not dianPao:
            hand.remove(last_tile)
        
        try:
            ans = MahjongFanCalculator(
                tuple(self.hand_fixed_data), tuple(hand), last_tile, 0, 
                playerID == self.myPlayerID, isJUEZHANG, isGANG, isLAST, 
                self.myPlayerID, self.quan
            )
        except Exception as err:
            if str(err) == 'ERROR_NOT_WIN':
                return 0
            else:
                return 0
        else:
            fan_count = 0
            for fan in ans:
                fan_count += fan[0]
            return fan_count
    
    def update_hand_history(self, request):
        """更新手牌和历史记录"""
        # 第0轮，确定位置
        if self.turnID == 0:
            _, myPlayerID, quan = request
            self.myPlayerID = int(myPlayerID)
            self.other_players_id = [(self.myPlayerID - i) % 4 for i in range(4)]
            self.player_positions = {}
            for position, id in enumerate(self.other_players_id):
                self.player_positions[id] = position
            self.quan = int(quan)
            return request
        
        # 第1轮，发牌
        if self.turnID == 1:
            for i in range(5, 18):
                tileInd = self.getTileInd(request[i])
                self.hand_tile[tileInd] += 1
                self.history_tile[tileInd] += 1
            return request
        
        if int(request[0]) == 3:
            request[0] = str(requests[request[2]].value)
        elif int(request[0]) == 2:
            request.insert(1, self.myPlayerID)
        
        request = self.update_status(
            request, self.hand_tile, self.history_tile, self.history_play,
            self.claim_on_table, self.last_play_tile, self.angang
        )
        return request
    
    def update_status(self, request, hand_tile, history_tile, history_play, claim_on_table, last_play_tile, angang):
        """更新游戏状态"""
        requestID = int(request[0])
        playerID = int(request[1])
        player_position = self.player_positions[playerID]
        
        if requests(requestID) in [requests.drawCard, requests.DRAW]:
            self.tile_count[playerID] -= 1
        
        if requests(requestID) == requests.drawCard:
            hand_tile[self.getTileInd(request[-1])] += 1
            history_tile[self.getTileInd(request[-1])] += 1
        elif requests(requestID) == requests.PLAY:
            play_tile = self.getTileInd(request[-1])
            history_play[player_position][play_tile] += 1
            last_play_tile[player_position] = play_tile
            if player_position == 0:
                hand_tile[play_tile] -= 1
            else:
                history_tile[play_tile] += 1
        elif requests(requestID) == requests.PENG:
            last_tile_ind = self.getTileInd(self.prev_request[-1])
            play_tile_ind = self.getTileInd(request[-1])
            claim_on_table[player_position][last_tile_ind] = 3
            history_play[player_position][play_tile_ind] += 1
            last_play_tile[player_position] = play_tile_ind
            if player_position != 0:
                history_tile[last_tile_ind] += 2
                history_tile[play_tile_ind] += 1
            else:
                last_player = int(self.prev_request[1])
                last_player_pos = self.player_positions[last_player]
                self.hand_fixed_data.append(('PENG', self.prev_request[-1], last_player_pos))
                hand_tile[last_tile_ind] -= 2
                hand_tile[play_tile_ind] -= 1
        elif requests(requestID) == requests.CHI:
            last_tile_ind = self.getTileInd(self.prev_request[-1])
            middle_tile, play_tile = request[3:5]
            middle_tile_ind = self.getTileInd(middle_tile)
            play_tile_ind = self.getTileInd(play_tile)
            claim_on_table[player_position][middle_tile_ind-1:middle_tile_ind+2] += 1
            history_play[player_position][play_tile_ind] += 1
            last_play_tile[player_position] = play_tile_ind
            if player_position != 0:
                history_tile[middle_tile_ind-1:middle_tile_ind+2] += 1
                history_tile[last_tile_ind] -= 1
                history_tile[play_tile_ind] += 1
            else:
                self.hand_fixed_data.append(('CHI', middle_tile, last_tile_ind - middle_tile_ind + 2))
                hand_tile[middle_tile_ind-1:middle_tile_ind+2] -= 1
                hand_tile[last_tile_ind] += 1
                hand_tile[play_tile_ind] -= 1
        elif requests(requestID) == requests.GANG:
            if requests(int(self.prev_request[0])) in [requests.drawCard, requests.DRAW]:
                request[2] = requests.ANGANG.name
                if player_position == 0:
                    gangTile = self.angang_tile
                    if gangTile != '':
                        gangTileInd = self.getTileInd(gangTile)
                        self.hand_fixed_data.append(('GANG', gangTile, 0))
                        claim_on_table[0][gangTileInd] = 4
                        hand_tile[gangTileInd] = 0
                else:
                    angang[player_position] += 1
            else:
                gangTileInd = self.getTileInd(self.prev_request[-1])
                request[2] = requests.MINGGANG.name
                history_tile[gangTileInd] = 4
                claim_on_table[player_position][gangTileInd] = 4
                if player_position == 0:
                    last_player = int(self.prev_request[1])
                    self.hand_fixed_data.append(
                        ('GANG', self.prev_request[-1], self.player_positions[last_player])
                    )
                    hand_tile[gangTileInd] = 0
        elif requests(requestID) == requests.BUGANG:
            bugang_tile_ind = self.getTileInd(request[-1])
            history_tile[bugang_tile_ind] = 4
            claim_on_table[player_position][bugang_tile_ind] = 4
            if player_position == 0:
                for id, comb in enumerate(self.hand_fixed_data):
                    if comb[1] == request[-1]:
                        self.hand_fixed_data[id] = ('GANG', comb[1], comb[2])
                        break
                hand_tile[bugang_tile_ind] = 0
        return request
    
    def build_output(self, response, cards_ind):
        """构建输出字符串"""
        if (responses.need_cards.value[response.value] == 1 and response != responses.CHI) or response == responses.PENG:
            response_name = response.name
            if response == responses.ANGANG:
                response_name = 'GANG'
            return '{} {}'.format(response_name, self.getTileName(cards_ind[0]))
        if response == responses.CHI:
            return 'CHI {} {}'.format(self.getTileName(cards_ind[0]), self.getTileName(cards_ind[1]))
        response_name = response.name
        if response == responses.MINGGANG:
            response_name = 'GANG'
        return response_name
    
    def getTileInd(self, tileName):
        """牌名转索引"""
        return tiles[tileName[0]].value + int(tileName[1]) - 1
    
    def getTileName(self, tileInd):
        """索引转牌名"""
        num = 1
        while True:
            if tileInd in tiles._value2member_map_:
                break
            num += 1
            tileInd -= 1
        return tiles(tileInd).name + str(num)


if __name__ == '__main__':
    # 模型路径（需要根据实际情况修改）
    MODEL_PATH = '../models/mahjong_model.pth'
    
    # 创建 agent 并运行
    agent = MahjongAgent(MODEL_PATH)
    agent.run()
