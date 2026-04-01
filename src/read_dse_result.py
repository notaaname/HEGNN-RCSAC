import os
import os.path as osp
import pickle

MACHSUITE_KERNEL = [ ]
poly_KERNEL = ['2mm',
                'mvt',  'gemver',  ]
dse_KERNELS = MACHSUITE_KERNEL + poly_KERNEL

ALGO_FOLDERS = [
    'exhaustive_now',
    'sac_reward_center',
    'nsga2',
    'aco',
    'ironman_pg',
    'ironman_ac',
    'lattice',
    'sa'
]

TARGET_ALGOS = [
    'sac_reward_center',
    'nsga2',
    'aco',
    'ironman_pg',
    'ironman_ac',
    'lattice',
    'sa'
]

BASE_DIR = '/home/test/zlc/HEGNN-RCSAC/Best_result'


def aggregate_reference_set(kernel):
    aggregated_points = {}

    for algo in ALGO_FOLDERS:
        file_path = osp.join(BASE_DIR, algo, f'{kernel}.pickle')
        if osp.exists(file_path):
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
                for item in data:
                    quality, point_key = item
                    if point_key not in aggregated_points or quality > aggregated_points[point_key]:
                        aggregated_points[point_key] = quality

    sorted_points = sorted(aggregated_points.items(), key=lambda x: x[1], reverse=True)
    reference_qualities = [q for k, q in sorted_points]
    return reference_qualities


if __name__ == '__main__':
    global_ref_dict = {}
    print("==================================================")
    print("--- Building Global Aggregated Reference Set (Gamma) ---")
    for kernel in dse_KERNELS:
        global_ref_dict[kernel] = aggregate_reference_set(kernel)
        print(f"[{kernel}] Aggregated {len(global_ref_dict[kernel])} global optimal solutions")
    print("==================================================\n")

    adrs_results = {k: {} for k in dse_KERNELS}

    print("--- Starting ADRS Calculation for All Algorithms ---")
    for algo in TARGET_ALGOS:
        print(f"\n>>> Evaluating Algorithm: {algo.upper()} <<<")
        av1 = 0
        valid_kernels = 0

        for kernel in dse_KERNELS:
            algo_path = osp.join(BASE_DIR, algo, f'{kernel}.pickle')
            if not osp.exists(algo_path):
                continue

            with open(algo_path, 'rb') as f:
                data = pickle.load(f)
                tmp = [item[0] for item in data]

            if not tmp or not global_ref_dict[kernel]:
                continue

            beh = sum(global_ref_dict[kernel]) / len(global_ref_dict[kernel])
            lia = sum(tmp) / len(tmp)

            temp = abs(lia - beh) / beh
            adrs_val = temp / 2

            print(f"  - {kernel}: {adrs_val:.4f}")
            av1 += adrs_val
            valid_kernels += 1

            adrs_results[kernel][algo] = adrs_val

        if valid_kernels > 0:
            print(f"  => [{algo.upper()}] Average ADRS: {av1 / valid_kernels:.4f}")


    excellent_kernels = 0
    for kernel in dse_KERNELS:
        if 'sac_reward_center' not in adrs_results[kernel]:
            continue

        kernel_rankings = sorted(adrs_results[kernel].items(), key=lambda x: x[1])

        rcsac_rank = -1
        for rank, (algo, adrs) in enumerate(kernel_rankings, start=1):
            if algo == 'sac_reward_center':
                rcsac_rank = rank
                break

        if rcsac_rank != -1 and rcsac_rank <= 3:
            excellent_kernels += 1
            print(f"\n✅ Kernel: {kernel} (Ranking: Top {rcsac_rank} / {len(kernel_rankings)})")
            print("   Leaderboard (Lower ADRS = Better):")
            for rank, (algo, adrs) in enumerate(kernel_rankings[:3], start=1):
                marker = "🚀" if algo == 'sac_reward_center' else "  "
                print(f"   {marker} Rank {rank}: {algo.ljust(18)} = {adrs:.4f}")

    if excellent_kernels == 0:
        print("\nUnfortunately, RCSAC did not rank in the top 3 on any kernel. Check training parameters or convergence.")

    print("\n==================================================")
