"""Reproduce the OLD code's data layout, torch SE computation, and numpy SE
computation verbatim, then compare them on identical inputs."""
import numpy as np, torch
np.random.seed(0)

# ---- verbatim from old code ----
def loc_init(Size_area, Dist_TX_RX, Num_D2D, Num_Ch):
    tx_loc = Size_area * (np.random.rand(Num_D2D, 2) - 0.5)
    rx_loc = np.zeros((Num_D2D + 1, 2))
    for i in range(Num_D2D):
        rx_loc[i, :] = Feasible_Loc_Init(tx_loc[i, :], Size_area, Dist_TX_RX)
    tx_loc_CUE = Size_area * (np.random.rand(Num_Ch, 2) - 0.5)
    return rx_loc, tx_loc, tx_loc_CUE
def Feasible_Loc_Init(Cur_loc, Size_area, Dist_TX_RX):
    while True:
        temp_dist = 2 * Dist_TX_RX * (np.random.rand(1, 2) - 0.5)
        temp_chan = Cur_loc + temp_dist
        if (np.max(abs(temp_chan)) <= Size_area / 2) and (np.linalg.norm(temp_dist) <= Dist_TX_RX):
            return temp_chan
def ch_gen(Size_area, D2D_dist, Num_D2D, Num_Ch, Num_samples, PL_alpha=38., PL_const=34.5):
    ch_w_fading = []
    for _ in range(Num_samples):
        rx_loc, tx_loc, tx_loc_CUE = loc_init(Size_area, D2D_dist, Num_D2D, Num_Ch)
        ch_w_temp_band = []
        for j in range(Num_Ch):
            tx_loc_with_CUE = np.vstack((tx_loc, tx_loc_CUE[j]))
            dist_vec = np.linalg.norm(rx_loc.reshape(Num_D2D + 1, 1, 2) - tx_loc_with_CUE, axis=2)
            dist_vec = np.maximum(dist_vec, 3)
            pu_ch_gain = 10 ** ((-PL_const - PL_alpha * np.log10(dist_vec)) / 10)
            multi_fading = 0.5 * (np.random.randn(Num_D2D + 1, Num_D2D + 1) ** 2 + np.random.randn(Num_D2D + 1, Num_D2D + 1) ** 2)
            final_ch = np.maximum(pu_ch_gain * multi_fading, 1e-30)
            ch_w_temp_band.append(np.transpose(final_ch))
        ch_w_fading.append(ch_w_temp_band)
    return np.array(ch_w_fading)

def cal_RATE_one_sample_one_channel(channel, tx_power, noise):
    diag_ch = np.diag(channel); inter_ch = channel - np.diag(diag_ch)
    tx_power_exp = np.expand_dims(tx_power, -1)
    tot_ch = np.multiply(channel, tx_power_exp.T); int_ch = np.multiply(inter_ch, tx_power_exp.T)
    sig_ch = np.sum(tot_ch - int_ch, axis=1); int_ch = np.sum(int_ch, axis=1)
    return np.log2(1.0 + np.divide(sig_ch, int_ch + noise))
def cal_CUE_INTER_one_sample_one_channel(channel, tx_power):
    diag_ch = np.diag(channel); inter_ch = channel - np.diag(diag_ch)
    tx_power_exp = np.expand_dims(tx_power, -1)
    return np.sum(np.multiply(inter_ch, tx_power_exp.T), axis=1)

def old_numpy_SE_and_I(channel, P, tx_max, noise, num_user):
    """returns per-sample sum SE over D2D users (no mask), and BS interference per channel as old code computes it"""
    S, K = channel.shape[0], channel.shape[1]
    tx_power = tx_max * np.hstack((P, np.ones((S, 1, K))))
    se = np.zeros(S); I = np.zeros((S, K))
    for i in range(S):
        cap = np.zeros(num_user + 1)
        for j in range(K):
            cap += cal_RATE_one_sample_one_channel(channel[i][j], tx_power[i, :, j], noise)
            I[i, j] = cal_CUE_INTER_one_sample_one_channel(channel[i][j], tx_power[i, :, j])[num_user]
        se[i] = np.sum(cap[:-1])
    return se, I

def old_torch_SE_and_I(chan_raw, P, tx_max, noise, num_user):
    """My_Loss internals, verbatim (chan already de-normalised)"""
    chan_rev = torch.tensor(chan_raw)                      # [B,K,N+1,N+1]
    P_DNN = torch.tensor(P)                                # [B,N,K]
    B, _, K = P_DNN.shape
    P_full = torch.cat((P_DNN, torch.ones((B, 1, K), dtype=P_DNN.dtype)), 1)
    P_rev_t = (tx_max * P_full).permute(0, 2, 1).unsqueeze(3)
    tot_gain = chan_rev * P_rev_t
    signal = torch.diagonal(tot_gain, 0, 2, 3)
    interference = torch.sum(tot_gain, 2) - signal
    DR = torch.log2(1 + signal / (interference + noise + 1e-30))
    se = torch.sum(torch.sum(DR, 1)[:, :num_user], 1)
    I = interference[:, :, -1]
    return se.numpy(), I.numpy()

# ---- physically correct reference: H_stored[k, tx, rx] = gain tx->rx ----
def correct_SE_and_I(channel, P, tx_max, noise, num_user):
    S, K, M, _ = channel.shape
    P_full = tx_max * np.concatenate([P, np.ones((S, 1, K))], 1)  # [S, N+1, K]
    se = np.zeros(S); I = np.zeros((S, K))
    for s in range(S):
        cap = np.zeros(M)
        for k in range(K):
            G = channel[s, k]            # G[tx, rx]
            p = P_full[s, :, k]          # power per tx
            rx_pow = (G * p[:, None])    # [tx, rx] power from tx at rx
            sig = np.diag(rx_pow)
            tot = rx_pow.sum(0)          # per rx
            cap += np.log2(1 + sig / (tot - sig + noise))
            I[s, k] = tot[-1] - sig[-1]  # D2D interference at BS (rx index N)
        se[s] = cap[:-1].sum()
    return se, I

N, K, S = 6, 3, 4
tx_max, noise = 1.0, 1e7 * 10 ** -17.4
ch = ch_gen(200., 200., N, K, S)
P = np.random.rand(S, N, K) * 0.3          # arbitrary soft allocation

se_np, I_np = old_numpy_SE_and_I(ch, P, tx_max, noise, N)
se_t, I_t = old_torch_SE_and_I(ch, P, tx_max, noise, N)
se_c, I_c = correct_SE_and_I(ch, P, tx_max, noise, N)
np.set_printoptions(precision=4, suppress=False)
print("sum-SE  old numpy :", se_np)
print("sum-SE  old torch :", se_t)
print("sum-SE  correct   :", se_c)
print("I_BS    old numpy :", I_np[0])
print("I_BS    old torch :", I_t[0])
print("I_BS    correct   :", I_c[0])
print("torch==correct:", np.allclose(se_t, se_c) and np.allclose(I_t, I_c))
print("numpy==correct:", np.allclose(se_np, se_c) and np.allclose(I_np, I_c))
# what the numpy evaluator is actually computing: the transposed-channel SE
se_np_T, I_np_T = correct_SE_and_I(np.swapaxes(ch, 2, 3), P, tx_max, noise, N)
print("numpy==correct_on_transposed_channel:", np.allclose(se_np, se_np_T) and np.allclose(I_np, I_np_T))
