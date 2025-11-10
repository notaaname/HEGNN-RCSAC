from utils import get_user, get_host
import argparse
import torch

#这里的perf==latency,quality==1 / latency
TARGETS = ['perf', 'quality', 'util-BRAM', 'util-DSP', 'util-LUT', 'util-FF',
           'total-BRAM', 'total-DSP', 'total-LUT', 'total-FF']




# MACHSUITE_KERNEL = [ 'stencil', 'nw']
# poly_KERNEL = ['2mm',    'bicg',
#                 'mvt',  'gemver',  'gesummv',
#                 'heat-3d', 'jacobi-1d']

MACHSUITE_KERNEL = [ 'stencil']
poly_KERNEL = ['2mm',    'bicg',
                'mvt',  'gemver',  'gesummv']
parser = argparse.ArgumentParser()

parser.add_argument('--model', default='simple')

dataset = 'programl'
parser.add_argument('--dataset', default=dataset)

benchmark = ['machsuite', 'poly']
parser.add_argument('--benchmarks', default=benchmark)

tag = 'whole-machsuite-poly'
parser.add_argument('--tag', default=tag)

encoder_path = None
# encoder_path = '/home/xulei/GNN-DSE/GNN-DSE/models/encoders.klepto'
parser.add_argument('--encoder_path', default=encoder_path)

TASK = 'regression'
parser.add_argument('--task', default=TASK)

SUBTASK = 'dse'
# SUBTASK = 'inference'
# SUBTASK = 'train'
parser.add_argument('--subtask', default=SUBTASK)
parser.add_argument('--val_ratio', type=float, default=0.15) # ratio of database for validation set

# explorer = 'exhaustive'

# explorer = 'ga'
# explorer = 'sa'
explorer = 'aco'
# explorer = 'qlea'
# explorer = 'lattice'

# explorer = 'sac'
# explorer = 'Ironman'
# explorer = 'Ironman-pg'
parser.add_argument('--explorer', default=explorer)



# GA参数
parser.add_argument('--ga_population_size', type=int, default=40, help='GA population size')
parser.add_argument('--ga_mutation_rate', type=float, default=0.2, help='GA mutation rate')
parser.add_argument('--ga_crossover_rate', type=float, default=0.2, help='GA crossover rate')
parser.add_argument('--ga_elite_size', type=int, default=10, help='GA elite size')
parser.add_argument('--ga_max_generations', type=int, default=10000, help='GA max generations')
parser.add_argument('--ga_timeout', type=int, default=3600, help='GA timeout in seconds')

# SA参数
parser.add_argument('--sa_initial_temp', type=float, default=100.0, help='SA initial temperature')
parser.add_argument('--sa_cooling_rate', type=float, default=0.99, help='SA cooling rate')
parser.add_argument('--sa_min_temp', type=float, default=0.01, help='SA minimum temperature')
parser.add_argument('--sa_iterations_per_temp', type=int, default=300, help='SA iterations per temperature')
parser.add_argument('--sa_timeout', type=int, default=3600, help='SA timeout in seconds')

# ACO参数
parser.add_argument('--aco_num_ants', type=int, default=200, help='ACO number of ants')
parser.add_argument('--aco_evaporation_rate', type=float, default=0.6, help='ACO pheromone evaporation rate')
parser.add_argument('--aco_alpha', type=float, default=2.0, help='ACO pheromone importance')
parser.add_argument('--aco_beta', type=float, default=2.0, help='ACO heuristic importance')
parser.add_argument('--aco_max_iterations', type=int, default=10000, help='ACO max iterations')
parser.add_argument('--aco_timeout', type=int, default=3600, help='ACO timeout in seconds')

parser.add_argument('--exploration_points', type=int, default=10,
                   help='最终探索的设计点数量')

model_tag = 'test'
parser.add_argument('--model_tag', default=model_tag)

parser.add_argument('--prune_util', default=True)
#prune_class为False会使得DSE不会事先检查有多少个无效的点
parser.add_argument('--prune_class', default=False)
# parser.add_argument('--prune_class', default=True)

parser.add_argument('--activation', default='elu')

# parser.add_argument('--force_regen', type=bool, default=True)
parser.add_argument('--force_regen', type=bool, default=False)

parser.add_argument('--no_pragma', type=bool, default=False)

pids = ['__PARA__L3', '__PIPE__L2', '__PARA__L1', '__PIPE__L0', '__TILE__L2', '__TILE__L0', '__PARA__L2', '__PIPE__L0']
parser.add_argument('--ordered_pids', default=pids)

multi_target = ['perf', 'util-LUT', 'util-FF', 'util-DSP', 'util-BRAM']
# multi_target = ['perf']
target = 'perf'
parser.add_argument('--target', default=multi_target)


# model_path = None
model_path = f'/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/save_models_and_data/regression_model_state_dict.pth'
parser.add_argument('--model_path', default=model_path)

class_model_path = None
# class_model_path = '/home/xulei/GNN-DSE/GNN-DSE/models/class_model_state_dict.pth'
parser.add_argument('--class_model_path', default=class_model_path)
parser.add_argument('--num_features', default=153)


parser.add_argument('--separate_perf', type = bool, default=False )

parser.add_argument('--num_layers', type=int, default=6)

parser.add_argument('--no_graph', type = bool, default=False )
parser.add_argument('--only_pragma', type = bool, default=False )
# gnn_type = 'gcn'
# gnn_type = 'gat'
gnn_type = 'transformer'
parser.add_argument('--gnn_type', type=str, default=gnn_type)
parser.add_argument('--encode_edge', type=bool, default=False)

parser.add_argument('--loss', type=str, default='RMSE')

# jkn_mode = 'lstm'
jkn_mode = 'max'
parser.add_argument('--jkn_mode', type=str, default=jkn_mode)
parser.add_argument('--jkn_enable', type=bool, default=True)
parser.add_argument('--node_attention', type=bool, default=True)

EPSILON = 1e-3
parser.add_argument('--epsilon', default=EPSILON)
NORMALIZER = 1e7
parser.add_argument('--normalizer', default=NORMALIZER)
# MAX_NUMBER = 3464510.00
MAX_NUMBER = 1e10
parser.add_argument('--max_number', default=MAX_NUMBER)

norm = 'speedup-log2' # 'const' 'log2' 'speedup' 'off' 'speedup-const' 'const-log2' 'none' 'speedup-log2'
parser.add_argument('--norm_method', default=norm)

parser.add_argument('--invalid', type = bool, default=False ) # False: do not include invalid designs

parser.add_argument('--all_kernels', type = bool, default=True)

parser.add_argument('--multi_target', type = bool, default=True)

parser.add_argument('--save_model', type = bool, default=True)

parser.add_argument('--encode_log', type = bool, default=False)

parser.add_argument('--D', type=int, default=64)

batch_size = 64
parser.add_argument('--batch_size', type=int, default=batch_size)

epoch_num = 500
parser.add_argument('--epoch_num', type=int, default=epoch_num)

gpu = 0
device = 'cuda:0'
# device = 'cpu'
parser.add_argument('--device', default=device)

parser.add_argument('--print_every_iter', type=int, default=100)

parser.add_argument('--plot_pred_points', type=bool, default=False)

best_result_path = '/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result'
parser.add_argument('--best_result_path', type=str, default=best_result_path)

dse_unseen_kernel = ['bicg', 'doitgen', 'gesummv', '2mm']
parser.add_argument('--dse_unseen_kernel', type=list, default=dse_unseen_kernel)
"""
Other info.
"""
parser.add_argument('--user', default=get_user())

parser.add_argument('--hostname', default=get_host())

FLAGS = parser.parse_args()