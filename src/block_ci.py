import os
import glob
import re
import numpy as np

bin_kb = 10  # 10, 25
base_dir = f"/mnt/d/TAD-MultiOmicsNet/GM12878/{bin_kb}kb/prediction_result_calls"
seed_list = [42, 43, 44, 45, 46]
block_mb = 0.5   # 0.5, 1, 2
n_replicates = 1000
threshold = 0.5

bin_per_block = int(block_mb * 1000 / bin_kb)
rng = np.random.default_rng(seed=42)


def load_one_npy(file_path):
    arr = np.load(file_path)
    true_label = arr[:, -3].astype(bool)
    prob = arr[:, -2]
    pred = arr[:, -1].astype(bool)
    tp_blk, fp_blk, fn_blk = [], [], []
    for start in range(0, len(true_label), bin_per_block):
        y_chunk = true_label[start:start + bin_per_block]
        p_chunk = pred[start:start + bin_per_block]
        tp = np.sum(np.logical_and(p_chunk, y_chunk))
        fp = np.sum(np.logical_and(p_chunk, ~y_chunk))
        fn = np.sum(np.logical_and(~p_chunk, y_chunk))
        tp_blk.append(int(tp))
        fp_blk.append(int(fp))
        fn_blk.append(int(fn))
    return np.array(tp_blk), np.array(fp_blk), np.array(fn_blk)


def calc_f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return 0.0 if denom <= 0 else 2.0 * tp / denom


def filter_chr20_22(file_list):
    keep = []
    for f in file_list:
        base = os.path.basename(f)
        if re.search(r"chr20|chr21|chr22", base):
            keep.append(f)
    def chr_key(x):
        b = os.path.basename(x)
        m = re.search(r"chr(\d+)", b)
        return int(m.group(1))
    keep = sorted(keep, key=chr_key)
    return keep


def run_one_seed(hic_folder, epi_folder):
    hic_all = sorted(glob.glob(os.path.join(hic_folder, "*.npy")))
    epi_all = sorted(glob.glob(os.path.join(epi_folder, "*.npy")))

    hic_files = filter_chr20_22(hic_all)
    epi_files = filter_chr20_22(epi_all)
    if len(hic_files)!=3 or len(epi_files)!=3:
        raise Exception(f"应当3个文件，hic={len(hic_files)},epi={len(epi_files)}")

    hic_blocks_list = []
    epi_blocks_list = []
    for hf, ef in zip(hic_files, epi_files):
        ht, hf_, hfn = load_one_npy(hf)
        et, ef_, efn = load_one_npy(ef)
        hic_blocks_list.append((ht, hf_, hfn))
        epi_blocks_list.append((et, ef_, efn))

    def total_f1(block_list):
        tp_sum, fp_sum, fn_sum = 0,0,0
        for tp_arr, fp_arr, fn_arr in block_list:
            tp_sum += tp_arr.sum()
            fp_sum += fp_arr.sum()
            fn_sum += fn_arr.sum()
        return calc_f1(tp_sum, fp_sum, fn_sum)

    f1_hic = total_f1(hic_blocks_list)
    f1_epi = total_f1(epi_blocks_list)
    delta_obs = f1_epi - f1_hic

    delta_samples = []
    for _ in range(n_replicates):
        tp_h, fp_h, fn_h = 0,0,0
        tp_e, fp_e, fn_e = 0,0,0
        for (ht, hf_, hfn), (et, ef_, efn) in zip(hic_blocks_list, epi_blocks_list):
            nblk = len(ht)
            idx = rng.integers(0, nblk, size=nblk)
            tp_h += ht[idx].sum()
            fp_h += hf_[idx].sum()
            fn_h += hfn[idx].sum()
            tp_e += et[idx].sum()
            fp_e += ef_[idx].sum()
            fn_e += efn[idx].sum()
        fh = calc_f1(tp_h, fp_h, fn_h)
        fe = calc_f1(tp_e, fp_e, fn_e)
        delta_samples.append(fe-fh)

    low, high = np.percentile(delta_samples, [2.5, 97.5])
    contain_zero = low <=0 <= high
    return f1_hic, f1_epi, delta_obs, low, high, contain_zero


# 循环所有seed
delta_list = []
print(f"==== bin={bin_kb}kb block={block_mb}Mb ====")
for sid in seed_list:
    hic_path = os.path.join(base_dir, f"HiC_seed{sid}")
    epi_path = os.path.join(base_dir, f"HiC_Ep_Mk_Gs_Af_seed{sid}")
    f1h, f1e, delta, ci_low, ci_high, cz = run_one_seed(hic_path, epi_path)
    delta_list.append(delta)
    print(f">>> seed{sid}")
    print(f"  F1 hic={f1h:.4f}, F1 epi={f1e:.4f}, delta={delta:+.4f}")
    print(f"  95CI: [{ci_low:+.4f}, {ci_high:+.4f}] contain_0:{cz}")

delta_arr = np.array(delta_list)
print("===== 5 seed汇总 =====")
print(f"ΔF1 mean = {delta_arr.mean():.4f}  std = {delta_arr.std():.4f}")



