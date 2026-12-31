import numpy as np
import pandas as pd

cell = "GM12878"
resolution = 10000    # Hi-C resolution (bp): 10000(10kb), 25000(25kb)
display_reso = int(resolution / 1000)
# Update this root_dir to your own project path before running
root_dir = "/mnt/d/TAD-MultiOmicsNet"
bin_size = resolution

chrs = list(range(1, 23))
for CHRidx in [0, 5, 10, 15]:
    leave_chr = [chrs[CHRidx]]
    rest_chrs = [x for x in chrs if x not in leave_chr]
    train_chrs = rest_chrs[0:10]
    val_chrs = rest_chrs[10:21]
    test_chrs = leave_chr
    # Generate bin coordinate csv for validation and test set
    task_configs = [
        {
            "chr_list": [f"chr{n}" for n in val_chrs],
            "hic_dir": f"{root_dir}/{cell}/{display_reso}kb/leaveONEchr/hic",
            "out_csv": f"{root_dir}/{cell}/{display_reso}kb/leaveONEchr/leave_chr{chrs[CHRidx]}/hic_val_coords_{display_reso}kb.csv"
        },
        {
            "chr_list": [f"chr{n}" for n in test_chrs],
            "hic_dir": f"{root_dir}/{cell}/{display_reso}kb/leaveONEchr/hic",
            "out_csv": f"{root_dir}/{cell}/{display_reso}kb/leaveONEchr/leave_chr{chrs[CHRidx]}/hic_predict_coords_{display_reso}kb.csv"
        }
    ]

    for task in task_configs:
        out_list = []
        for ch in task["chr_list"]:
            hic_path = f"{task['hic_dir']}/GM12878_{display_reso}kb_{ch}-matrix.npy"
            hic_mat = np.load(hic_path)
            n_bin = hic_mat.shape[0]

            coords = []
            for i in range(n_bin):
                s = i * bin_size
                e = s + bin_size
                coords.append([ch, s, e])

            df_ch = pd.DataFrame(coords, columns=["chr", "start", "end"])
            out_list.append(df_ch)
            print(f"{ch} generated bin count: {n_bin}")

        df_total = pd.concat(out_list, axis=0, ignore_index=True)
        df_total.to_csv(task["out_csv"], index=False)
        print(f"\nSaved coordinate file: {task['out_csv']}")
        print(f"Total bins: {len(df_total)}\n")