"""
Implementasi CNN-DQN murni NumPy (tanpa PyTorch/GPU) sesuai Progres 3 Tabel 3.1:
- Arsitektur: Conv 3x3 (16 filter, padding=1/same) + ReLU
              -> FC 128 + ReLU
              -> FC 36 (output Q-value tiap petak)
- Total parameter: tepat 78.804 parameter
  * Conv1 W (16, 2, 3, 3) = 288, b (16,) = 16       -> 304
  * FC1   W (576, 128)    = 73.728, b (128,) = 128  -> 73.856
  * FC2   W (128, 36)     = 4.608, b (36,) = 36     -> 4.644
  * Total                                           = 78.804
- Optimizer: Adam (lr=0.001)
- Loss: Huber (delta=1.0)
- Replay Buffer: 50.000 transisi, batch 64, update tiap 4 langkah
- Target Network: salin tiap 500 update
- Mendukung toggle Double DQN (untuk eksperimen ablasi T4)
- Dilengkapi pemeriksaan gradien numerik (numerical_gradient_check)
"""

from __future__ import annotations
import numpy as np
from typing import Dict, Optional, Tuple

BOARD_SIZE = 6
NUM_ACTIONS = 36


def _im2col_3x3_pad1(x: np.ndarray) -> np.ndarray:
    """
    Konversi input (N, C, 6, 6) menjadi matriks kolom (N*36, C*9)
    untuk konvolusi 3x3 stride=1 padding=1 tanpa loop lambat.
    """
    n, c, h, w = x.shape
    x_pad = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="constant")
    cols = np.empty((n, c, 3, 3, h, w), dtype=np.float32)
    for kh in range(3):
        for kw in range(3):
            cols[:, :, kh, kw, :, :] = x_pad[:, :, kh : kh + h, kw : kw + w]
    # (N, H, W, C, 3, 3) -> (N*H*W, C*9)
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * h * w, c * 9)


def _col2im_3x3_pad1(dcol: np.ndarray, n: int, c: int, h: int, w: int) -> np.ndarray:
    """Operasi adjoint dari _im2col_3x3_pad1 untuk propagasi balik."""
    dx_pad = np.zeros((n, c, h + 2, w + 2), dtype=np.float32)
    dcol_r = dcol.reshape(n, h, w, c, 3, 3).transpose(0, 3, 4, 5, 1, 2)
    for kh in range(3):
        for kw in range(3):
            dx_pad[:, :, kh : kh + h, kw : kw + w] += dcol_r[:, :, kh, kw, :, :]
    return dx_pad[:, :, 1 : h + 1, 1 : w + 1]


class ConvDQNNumPy:
    """Jaringan Conv 3x3 (16) -> ReLU -> FC 128 -> ReLU -> FC 36 (78.804 param)."""

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        # He initialization untuk ReLU
        self.params: Dict[str, np.ndarray] = {
            "W1": (rng.standard_normal((16, 2, 3, 3)) * np.sqrt(2.0 / 18.0)).astype(np.float32),
            "b1": np.zeros(16, dtype=np.float32),
            "W2": (rng.standard_normal((576, 128)) * np.sqrt(2.0 / 576.0)).astype(np.float32),
            "b2": np.zeros(128, dtype=np.float32),
            "W3": (rng.standard_normal((128, 36)) * np.sqrt(2.0 / 128.0)).astype(np.float32),
            "b3": np.zeros(36, dtype=np.float32),
        }
        assert self.count_parameters() == 78_804, (
            f"Jumlah parameter tidak sesuai Tabel 3.1: {self.count_parameters()}"
        )
        # State Adam
        self.m: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.adam_t = 0

    def count_parameters(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def copy_from(self, other: "ConvDQNNumPy") -> None:
        for k in self.params:
            self.params[k][...] = other.params[k]

    def get_weights(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def set_weights(self, weights: Dict[str, np.ndarray]) -> None:
        for k in self.params:
            self.params[k][...] = weights[k]

    def forward(
        self, x: np.ndarray, cache: bool = False
    ) -> np.ndarray | Tuple[np.ndarray, dict]:
        """
        x: shape (N, 2, 6, 6) atau (2, 6, 6) float32.
        Output: Q-values shape (N, 36).
        """
        if x.ndim == 3:
            x = x[None, ...]
        n = x.shape[0]
        p = self.params

        col = _im2col_3x3_pad1(x)  # (N*36, 18)
        w1_mat = p["W1"].reshape(16, 18).T  # (18, 16)
        z1 = col @ w1_mat + p["b1"]  # (N*36, 16)
        a1 = np.maximum(0.0, z1)
        # Reshape ke (N, 16, 6, 6) lalu flatten (N, 576) agar kanal-pertama konsisten
        a1_flat = a1.reshape(n, 36, 16).transpose(0, 2, 1).reshape(n, 576)

        z2 = a1_flat @ p["W2"] + p["b2"]  # (N, 128)
        a2 = np.maximum(0.0, z2)

        q = a2 @ p["W3"] + p["b3"]  # (N, 36)

        if not cache:
            return q
        ctx = {
            "x": x,
            "col": col,
            "z1": z1,
            "a1_flat": a1_flat,
            "z2": z2,
            "a2": a2,
        }
        return q, ctx

    def backward_huber(
        self,
        q_pred: np.ndarray,
        actions: np.ndarray,
        targets: np.ndarray,
        ctx: dict,
        delta: float = 1.0,
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """
        Hitung loss Huber pada aksi terpilih dan kembalikan gradien semua parameter.
        """
        n = q_pred.shape[0]
        idx = np.arange(n)
        diff = q_pred[idx, actions] - targets  # (N,)
        abs_d = np.abs(diff)
        quad = abs_d <= delta
        loss_vec = np.where(quad, 0.5 * diff * diff, delta * (abs_d - 0.5 * delta))
        loss = float(np.mean(loss_vec))

        # dL/dq_selected
        d_sel = np.where(quad, diff, delta * np.sign(diff)).astype(np.float32) / float(n)
        dq = np.zeros_like(q_pred, dtype=np.float32)
        dq[idx, actions] = d_sel

        p = self.params
        grads: Dict[str, np.ndarray] = {}

        grads["W3"] = ctx["a2"].T @ dq
        grads["b3"] = np.sum(dq, axis=0)
        da2 = dq @ p["W3"].T

        dz2 = da2 * (ctx["z2"] > 0.0)
        grads["W2"] = ctx["a1_flat"].T @ dz2
        grads["b2"] = np.sum(dz2, axis=0)
        da1_flat = dz2 @ p["W2"].T

        da1 = da1_flat.reshape(n, 16, 36).transpose(0, 2, 1).reshape(n * 36, 16)
        dz1 = da1 * (ctx["z1"] > 0.0)

        dw1_mat = ctx["col"].T @ dz1  # (18, 16)
        grads["W1"] = dw1_mat.T.reshape(16, 2, 3, 3)
        grads["b1"] = np.sum(dz1, axis=0)
        return loss, grads

    def adam_step(
        self,
        grads: Dict[str, np.ndarray],
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        clip_norm: float = 5.0,
    ) -> None:
        # Global gradient clipping untuk stabilitas self-play
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = np.sqrt(total_sq)
        scale = min(1.0, clip_norm / (norm + 1e-12))

        self.adam_t += 1
        bc1 = 1.0 - beta1 ** self.adam_t
        bc2 = 1.0 - beta2 ** self.adam_t

        for k in self.params:
            g = grads[k] * scale
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            self.params[k] -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)


class ReplayBuffer:
    """Circular replay buffer ukuran tetap (default 50.000 sesuai Tabel 3.1)."""

    def __init__(self, capacity: int = 50_000, seed: int = 0) -> None:
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.states = np.zeros((capacity, 2, 6, 6), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, 2, 6, 6), dtype=np.float32)
        self.next_masks = np.zeros((capacity, 36), dtype=bool)
        self.dones = np.zeros(capacity, dtype=bool)
        self.ptr = 0
        self.size = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ) -> None:
        i = self.ptr
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.next_masks[i] = next_mask
        self.dones[i] = done
        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.next_masks[idx],
            self.dones[idx],
        )


def compute_dqn_targets(
    online_net: ConvDQNNumPy,
    target_net: ConvDQNNumPy,
    rewards: np.ndarray,
    next_states: np.ndarray,
    next_masks: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    double_dqn: bool = False,
    zero_sum_negate: bool = True,
) -> np.ndarray:
    """
    Hitung target TD untuk permainan zero-sum bergiliran:
    - Karena next_state direpresentasikan dari sudut pandang LAWAN,
      nilai terbaik lawan harus dinegasikan jika zero_sum_negate=True:
        y = r - gamma * Q_target(s', a*)   (jika done=False)
        y = r                              (jika done=True)
    - Jika double_dqn=True, a* dipilih oleh online_net, lalu dinilai target_net.
    """
    n = rewards.shape[0]
    q_target_next = target_net.forward(next_states)
    q_target_next_masked = np.where(next_masks, q_target_next, -1e9)

    if double_dqn:
        q_online_next = online_net.forward(next_states)
        q_online_next_masked = np.where(next_masks, q_online_next, -1e9)
        best_next_a = np.argmax(q_online_next_masked, axis=1)
        next_val = q_target_next[np.arange(n), best_next_a]
    else:
        next_val = np.max(q_target_next_masked, axis=1)

    next_val = np.where(dones, 0.0, next_val)
    if zero_sum_negate:
        targets = rewards - gamma * next_val
    else:
        targets = rewards + gamma * next_val
    return targets.astype(np.float32)


def numerical_gradient_check(seed: int = 42, eps: float = 1e-3) -> float:
    """
    Uji kebenaran propagasi balik analitik vs selisih hingga tengah (central difference).
    Mengembalikan relative error maksimum pada sampel bobot tiap lapisan.
    """
    rng = np.random.default_rng(seed)
    net = ConvDQNNumPy(seed=seed)
    x = rng.standard_normal((2, 2, 6, 6)).astype(np.float32)
    actions = np.array([5, 14], dtype=np.int32)
    targets = np.array([0.8, -0.6], dtype=np.float32)

    q, ctx = net.forward(x, cache=True)
    _, grads = net.backward_huber(q, actions, targets, ctx, delta=1.0)

    def _loss_only() -> float:
        qp = net.forward(x, cache=False)
        d = qp[np.arange(2), actions] - targets
        ad = np.abs(d)
        return float(np.mean(np.where(ad <= 1.0, 0.5 * d * d, ad - 0.5)))

    max_rel_err = 0.0
    for name in ("W1", "b1", "W2", "b2", "W3", "b3"):
        param = net.params[name]
        g_ana = grads[name]
        # Uji hingga 5 elemen per tensor agar cepat
        flat_size = param.size
        indices = rng.choice(flat_size, size=min(5, flat_size), replace=False)
        for fi in indices:
            orig = float(param.flat[fi])
            param.flat[fi] = orig + eps
            lp = _loss_only()
            param.flat[fi] = orig - eps
            lm = _loss_only()
            param.flat[fi] = orig
            g_num = (lp - lm) / (2.0 * eps)
            g_a = float(g_ana.flat[fi])
            denom = max(1e-6, abs(g_num) + abs(g_a))
            rel = abs(g_num - g_a) / denom
            if rel > max_rel_err:
                max_rel_err = rel
    return max_rel_err


if __name__ == "__main__":
    model = ConvDQNNumPy(seed=0)
    print(f"Total parameter CNN-DQN: {model.count_parameters():,}")
    err = numerical_gradient_check()
    print(f"Max relative gradient error: {err:.2e}")