import pickle
from utils import get_root_path
import os.path as osp




MACHSUITE_KERNEL = [ 'stencil']
poly_KERNEL = ['2mm', 'bicg',
                'mvt',  'gemver',  'gesummv'
                ]

dse_KERNELS = MACHSUITE_KERNEL + poly_KERNEL

if __name__ == '__main__':
    
    res_1 = []
    dict1 = {}
    for kernel in dse_KERNELS:
        with open(osp.join(f'/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/exhaustive/{kernel}.pickle'), 'rb') as f:
            data = pickle.load(f)
            data_list = []
            for i in data:
                data_1, _ = i
                data_list.append(data_1)
            dict1[kernel] = data_list
    av1 = 0
    for kernel in dse_KERNELS:
        with open(osp.join(f'/home/test/zlc/gnn-dse-sac-ga/sac_ga/GNN-DSE/Best_result/aco/{kernel}.pickle'), 'rb') as f:
            data = pickle.load(f)
            tmp = []
            temp = 0
            beh = sum(dict1[kernel]) / len(dict1[kernel])
            for i in data:
                l1, _ = i
                tmp.append(l1)
            lia = sum(tmp) / len(tmp)
            temp += abs(lia - beh) / beh
            print(f'{kernel} ADRS: {temp / 2}')
            av1 += temp / 2
    print(f'AVG ADRS: {av1 / len(dse_KERNELS)}')


