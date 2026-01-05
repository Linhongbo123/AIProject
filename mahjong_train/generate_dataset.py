import json
from MahjongGB import MahjongFanCalculator
import numpy as np
import sys
import os
from enum import Enum
from copy import deepcopy
import argparse

parser = argparse.ArgumentParser(description='Generate Mahjong Dataset')
parser.add_argument('--training_data', type=str, default='../training_data', help='path to training data folder')
parser.add_argument('--output_path', type=str, default='../dataset', help='output dataset path')
args = parser.parse_args()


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

# store all data
class dataManager:
    def __init__(self):
        self.reset('all')

    def reset(self, which_part):
        assert which_part in ['all', 'play', 'action', 'claim']
        doc_dict = {
            "tile_feats": [],
            "game_feats": [],
            "mask": [],
            "target": []
        }
        if which_part == 'all':
            self.doc = {
                "play": deepcopy(doc_dict),
                "action": deepcopy(doc_dict),
                "claim": deepcopy(doc_dict)
            }
        else:
            self.doc[which_part] = deepcopy(doc_dict)

    def save_data(self, output_path, round_count):
        """保存数据集到文件"""
        os.makedirs(output_path, exist_ok=True)
        
        for kind in ['play', 'action', 'claim']:
            data = self.doc[kind]
            if len(data['tile_feats']) > 0:
                filename = f'{output_path}/{kind}_dataset_{round_count}.npz'
                np.savez_compressed(
                    filename,
                    tile_feats=np.array(data['tile_feats']),
                    game_feats=np.array(data['game_feats']),
                    mask=np.array(data['mask']),
                    target=np.array(data['target'])
                )
                print(f'Saved {kind} dataset: {len(data["tile_feats"])} samples -> {filename}')
        
        self.reset('all')


class DatasetGenerator():
    def __init__(self, output_path):
        self.output_path = output_path
        self.training_data = dataManager()
        self.total_tiles = 34
        self.total_actions = 8
        self.reset()
        self.round_count = 0

    def reset(self):
        self.hand_tile = np.zeros(self.total_tiles, dtype=int)
        self.history_tile = np.zeros(self.total_tiles, dtype=int)
        self.history_play = np.zeros((4, self.total_tiles), dtype=int)
        self.claim_on_table = np.zeros((4, self.total_tiles), dtype=int)
        self.hand_fixed = self.claim_on_table[0]
        self.last_play_tile = np.zeros(4, dtype=int)
        self.angang = np.zeros(4, dtype=int)
        self.fan_count = 0
        self.hand_fixed_data = []
        self.turnID = 0
        self.tile_count = [21, 21, 21, 21]
        self.myPlayerID = 0
        self.quan = 0
        self.prev_request = ''
        self.angang_tile = ''

    def save_dataset_batch(self):
        """保存数据集"""
        self.training_data.save_data(self.output_path, self.round_count)
        self.round_count += 1

    def generate_from_file(self, request=None, response_target=None, fname=None):
        """从文件数据生成数据集特征"""
        if fname:
            self.fname = fname
        
        request = request.split(' ')
        request = self.update_hand_history(request)
        
        if self.turnID <= 1:
            pass  # 前两轮不处理
        else:
            available_action_mask, available_tile_mask = self.update_available_action_mask(request)
            tile_feats = self.build_input(self.hand_tile, self.history_tile, self.history_play,
                                          self.claim_on_table, self.last_play_tile)
            game_feats = np.concatenate((self.angang[1:], available_action_mask,
                                          [self.hand_tile.sum()], *np.eye(4)[[self.quan, self.myPlayerID]], self.tile_count))

            def judge_response(available_action_mask):
                if available_action_mask.sum() == available_action_mask[responses.PASS.value]:
                    return False
                return True

            if response_target is not None and judge_response(available_action_mask):
                data = self.training_data.doc
                response_target = response_target.split(' ')
                response_name = response_target[0]
                
                if response_name == 'GANG':
                    if len(response_target) > 1:
                        response_name = 'ANGANG'
                        self.angang_tile = response_target[-1]
                    else:                                                  
                        response_name = 'MINGGANG'
                
                if available_action_mask.sum() > 1:
                    action_target = responses[response_name].value
                    data["action"]['tile_feats'].append(tile_feats)
                    data["action"]['mask'].append(available_action_mask)
                    data["action"]['target'].append(action_target)
                    data["action"]['game_feats'].append(game_feats)

                available_tile_mask = available_tile_mask[responses[response_name].value]
                if responses[response_name] in [responses.CHI, responses.ANGANG, responses.BUGANG]:
                    data["claim"]['mask'].append(available_tile_mask)
                    data["claim"]['tile_feats'].append(tile_feats)
                    data["claim"]['game_feats'].append(game_feats)
                    data["claim"]['target'].append(self.getTileInd(response_target[1]))

                if responses[response_name] in [responses.PLAY, responses.CHI, responses.PENG]:
                    if responses[response_name] == responses.PLAY:
                        play_target = self.getTileInd(response_target[1])
                        tile_mask = available_tile_mask
                    else:
                        if responses[response_name] == responses.CHI:
                            chi_peng_ind = self.getTileInd(response_target[1])
                        else:
                            chi_peng_ind = self.getTileInd(request[-1])
                        play_target = self.getTileInd(response_target[-1])
                        tile_feats, game_feats, tile_mask = self.simulate_chi_peng(request, responses[response_name], chi_peng_ind, True)
                    
                    data['play']['tile_feats'].append(tile_feats)
                    data['play']['mask'].append(tile_mask)
                    data['play']['game_feats'].append(game_feats)
                    data['play']['target'].append(play_target)

        self.prev_request = request
        self.turnID += 1

    def build_input(self, my_free, history, play_history, on_table, last_play):
        temp = np.array([my_free, 4 - history])
        one_hot_last_play = np.eye(self.total_tiles)[last_play]
        tile_feats = np.concatenate((temp, on_table, play_history, one_hot_last_play))
        return tile_feats

    def simulate_chi_peng(self, request, response, chi_peng_ind, only_feature=False):
        last_tile_played = self.getTileInd(request[-1])
        available_tile_play_mask = np.zeros(self.total_tiles, dtype=int)
        hand_tile, claim_on_table = self.hand_tile.copy(), self.claim_on_table.copy()
        if response == responses.CHI:
            hand_tile[chi_peng_ind - 1:chi_peng_ind + 2] -= 1
            hand_tile[last_tile_played] += 1
            claim_on_table[0][chi_peng_ind - 1:chi_peng_ind + 2] += 1
            is_chi = True
        else:
            chi_peng_ind = last_tile_played
            hand_tile[last_tile_played] -= 2
            claim_on_table[0][last_tile_played] += 3
            is_chi = False
        self.update_available_tile_mask(available_tile_play_mask, responses.PLAY, last_tile_played,
                                       chi_peng_ind=chi_peng_ind, is_chi=is_chi)
        tile_feats = self.build_input(hand_tile, self.history_tile, self.history_play, claim_on_table, self.last_play_tile)
        if only_feature:
            action_mask = np.zeros(self.total_actions, dtype=int)
            action_mask[responses.PLAY.value] = 1
            game_feats = np.concatenate((self.angang[1:], action_mask, [hand_tile.sum()], *np.eye(4)[[self.quan, self.myPlayerID]], self.tile_count))
            return tile_feats, game_feats, available_tile_play_mask

    def update_available_action_mask(self, request):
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
                if self.tile_count[self.myPlayerID] == 0 and response in [responses.ANGANG, responses.BUGANG]:
                    continue
                self.update_available_tile_mask(available_tile_mask[response.value], response, last_tile_ind)
                if available_tile_mask[response.value].sum() > 0:
                    available_action_mask[response.value] = 1
            
            if requests(int(self.prev_request[0])) in [requests.ANGANG, requests.BUGANG]:
                isHu = self.judgeHu(last_tile, playerID, True)
            else:
                isHu = self.judgeHu(last_tile, playerID, False)
            if isHu >= 8:
                available_action_mask[responses.HU.value] = 1
                self.fan_count = isHu
        else:
            available_action_mask[responses.PASS.value] = 1
            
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
                        self.fan_count = isHu
            
            if requests(requestID) == requests.BUGANG and playerID != myPlayerID:
                isHu = self.judgeHu(last_tile, playerID, True, dianPao=True)
                if isHu >= 8:
                    available_action_mask[responses.HU.value] = 1
                    self.fan_count = isHu
        
        return available_action_mask, available_tile_mask

    def update_available_tile_mask(self, available_tile_mask, response, last_tile_ind, chi_peng_ind=None, is_chi=False):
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
            ans = MahjongFanCalculator(tuple(self.hand_fixed_data), tuple(hand), last_tile, 0, playerID==self.myPlayerID,
                                       isJUEZHANG, isGANG, isLAST, self.myPlayerID, self.quan)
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
        if self.turnID == 0:
            _, myPlayerID, quan = request
            self.myPlayerID = int(myPlayerID)
            self.other_players_id = [(self.myPlayerID - i) % 4 for i in range(4)]
            self.player_positions = {}
            for position, id in enumerate(self.other_players_id):
                self.player_positions[id] = position
            self.quan = int(quan)
            return request
        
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
        
        request = self.update_status(request, self.hand_tile, self.history_tile, self.history_play,
                                   self.claim_on_table, self.last_play_tile, self.angang)
        return request

    def update_status(self, request, hand_tile, history_tile, history_play, claim_on_table, last_play_tile, angang):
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
                    if gangTile == '':
                        pass
                    else:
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
                            ('GANG', self.prev_request[-1], self.player_positions[last_player]))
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

    def getTileInd(self, tileName):
        if tileName[0] == 'H':
            print('hua ' + self.fname)
        return tiles[tileName[0]].value + int(tileName[1]) - 1

    def getTileName(self, tileInd):
        num = 1
        while True:
            if tileInd in tiles._value2member_map_:
                break
            num += 1
            tileInd -= 1
        return tiles(tileInd).name + str(num)


def generate_dataset():
    training_data_path = args.training_data
    output_path = args.output_path
    
    print('='*80)
    print('开始生成数据集...')
    print(f'训练数据路径: {training_data_path}')
    print(f'输出路径: {output_path}')
    print('='*80)
    
    generator = DatasetGenerator(output_path)
    count = 0
    save_interval = 5000  # 每5000局保存一次
    
    training_data_files = os.listdir(training_data_path)
    
    for fname in training_data_files:
        if fname[-1] == 'y':
            continue
        
        with open('{}/{}'.format(training_data_path, fname), 'r') as f:
            rounds_data = json.load(f)
            
            for round_data in rounds_data:
                for j in range(4):
                    count += 1
                    
                    # 显示进度
                    if count % 100 == 0:
                        print(f'\r处理进度: {count} 局', end='', flush=True)
                    
                    train_requests = round_data["requests"][j]
                    first_request = '0 {} {}'.format(j, 0)
                    train_requests.insert(0, first_request)
                    train_responses = ['PASS'] + round_data["responses"][j]
                    
                    for _request, _response in zip(train_requests, train_responses):
                        generator.generate_from_file(_request, _response, round_data['fname'])
                    
                    generator.reset()
                    
                    # 定期保存数据集
                    if count % save_interval == 0:
                        print(f'\n保存数据集批次 {generator.round_count}...')
                        generator.save_dataset_batch()
    
    # 保存最后一批数据
    print(f'\n保存最后一批数据...')
    generator.save_dataset_batch()
    
    print('\n' + '='*80)
    print(f'数据集生成完成！共处理 {count} 局对局')
    print(f'数据集保存在: {output_path}')
    print('='*80)


if __name__ == '__main__':
    generate_dataset()
