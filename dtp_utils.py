"""
dtp_utils.py
============
Two standalone utility classes extracted from memory_vit_debias.py.

  GramMemory        — cross-batch Gram matrix accumulation for stable pinv updates
  AttentionDebiaser — debiased Q/K targets derived from sharpened attention maps

Both classes are framework-agnostic (pure PyTorch, no HuggingFace dependency)
and can be dropped into any ViT / transformer training loop.
"""

import math
import torch
import torch.nn.functional as F


# ═══════════════════════════════════════════════════════════════════════════════
# Class 1: GramMemory
# ═══════════════════════════════════════════════════════════════════════════════

class GramMemory:
    """
    Cross-batch Gram matrix memory for numerically stable pseudo-inverse updates.

    Motivation
    ----------
    A single mini-batch gives a noisy estimate of the input covariance
    H = X X^T.  When used as the denominator in the ridge pseudo-inverse 
    dW = T X^T (X X^T + λI)^{-1}

    a noisy H leads to unstable weight updates.  By accumulating H across
    all batches within an epoch (with a decay factor on non-initial batches),
    the estimate becomes progressively more stable as the epoch progresses —
    similar to how second-order methods use the Fisher matrix.

    Algorithm
    ---------
    For batch t within an epoch:
        P_t    = X_t X_t^T
        if t > 0: P_t *= decay          (down-weight older batches)
        H      += P_t                   (running sum)

    At the start of each epoch call reset() to clear H.

    Usage
    -----
        mem = GramMemory(dim=384, decay=0.95)

        for epoch in range(epochs):
            mem.reset()
            for X_batch, T_batch in loader:
                X = X_batch.t()          # (Din, M)
                H = mem.update(X)        # accumulated (Din, Din)
                dW = pinv_solve(X, T_batch.t(), H_running=H)
                W += lr * dW
    """

    def __init__(self, dim: int, decay: float = 0.95):
        """
        Parameters
        ----------
        dim   : input feature dimension (Din)
        decay : multiplier applied to non-initial batches (0 < decay ≤ 1).
                decay=1.0 gives equal weight to all batches (simple sum).
                decay<1.0 gives slightly less weight to later batches,
                preventing any single late batch from dominating H.
        """
        self.dim     = dim
        self.decay   = decay
        self._H      : torch.Tensor | None = None
        self._initial: bool = True

    # ── public API ────────────────────────────────────────────────────────────

    def reset(self):
        """Clear accumulated H. Call at the start of each epoch."""
        self._H       = None
        self._initial = True

    def update(self, X: torch.Tensor) -> torch.Tensor:
        """
        Incorporate one batch of column-stacked activations into H.

        Parameters
        ----------
        X : (Din, M)  column-stacked input activations for the current batch.

        Returns
        -------
        H : (Din, Din)  updated accumulated Gram matrix.
        """
        P = X @ X.t()                          # (Din, Din) current-batch gram
        if not self._initial:
            P = self.decay * P                 # decay non-initial batches
        if self._H is None:
            self._H = P.clone()
        else:
            self._H = self._H + P
        self._initial = False
        return self._H

    @property
    def H(self) -> torch.Tensor | None:
        """Current accumulated Gram matrix, or None if not yet updated."""
        return self._H

    def ridge_solve(self, X: torch.Tensor, T: torch.Tensor,
                    C: float = 1.0) -> torch.Tensor:
        """
        Convenience: compute the ridge pseudo-inverse weight update using the
        accumulated H as the (stable) denominator.

            dW = T X^T (H + λI)^{-1}

        Parameters
        ----------
        X : (Din, M)   column-stacked inputs  (current batch)
        T : (Dout, M)  column-stacked targets (current batch)
        C : regularisation strength multiplier

        Returns
        -------
        dW : (Dout, Din)
        """
        if self._H is None:
            raise RuntimeError("update() must be called at least once before ridge_solve()")

        Din = self._H.size(0)
        diag_mean = self._H.diagonal().mean().clamp(min=1e-6)
        lam = C * diag_mean + 1e-2
        reg = self._H + lam * torch.eye(Din, device=self._H.device, dtype=self._H.dtype)

        try:
            A = torch.linalg.solve(reg, X)         # (Din, M) = reg^{-1} X
        except RuntimeError:
            A = torch.linalg.pinv(reg) @ X

        return T @ A.t()                            # (Dout, Din)

    def __repr__(self) -> str:
        status = "initialised" if self._H is None else f"H shape={tuple(self._H.shape)}"
        return f"GramMemory(dim={self.dim}, decay={self.decay}, {status})"


# ═══════════════════════════════════════════════════════════════════════════════
# Class 2: AttentionDebiaser
# ═══════════════════════════════════════════════════════════════════════════════

class AttentionDebiaser:
    """
    Derives role-differentiated DTP targets for Q, K, and V projections.

    Motivation
    ----------
    Standard DTP gives Q, K, and V the same top-down content target t_hidden,
    ignoring their distinct roles in attention:

        V  — "what to output"        → should follow t_hidden directly
        Q  — "what to query"         → should produce logits matching A*
        K  — "what to be queried by" → should produce logits^T matching A*

    Giving Q/K the same target as V creates a bias: the weight updates
    for Q and K are misaligned with their actual function.

    Algorithm
    ---------
    Given current attention probabilities A (B, heads, N, N):

    1. Sharpen A to get desired attention A*:
           A* = softmax(log(A) / τ)          (τ=0.5 sharpens, τ→∞ flattens)

    2. Convert to desired pre-softmax logits:
           L* = log(A*) * sqrt(dh)

    3. Q target (fix K, solve for Q):
           Q*_heads = L* @ K_heads           (B, heads, N, dh)
           Q* = reshape → RMS-normalise to match current Q scale

    4. K target (fix Q, solve for K):
           K*_heads = L*^T @ Q_heads         (B, heads, N, dh)
           K* = reshape → RMS-normalise to match current K scale

    5. V target stays as t_hidden (content signal, no change).

    Usage
    -----
        debiaser = AttentionDebiaser(num_heads=6, head_dim=64, temperature=0.5)

        # inside target_prop_pass, for each layer i (top → bottom):
        Q_tgt, K_tgt, V_tgt = debiaser.compute_targets(
            attn_probs = model._attn_probs[i],   # (B, heads, N, N)
            Q          = model._layer_Q[i],       # (B, N, D)
            K          = model._layer_K[i],       # (B, N, D)
            t_hidden   = t_hidden,                # (B, N, D) content target
        )
        dtp_q[i].set_target(Q_tgt)
        dtp_k[i].set_target(K_tgt)
        dtp_v[i].set_target(V_tgt)
    """

    def __init__(self, num_heads: int, head_dim: int, temperature: float = 0.5):
        """
        Parameters
        ----------
        num_heads   : number of attention heads (h)
        head_dim    : dimension per head (dh = D / h)
        temperature : sharpening temperature τ.
                      τ < 1 → sharper (more selective attention).
                      τ = 1 → no change.
                      τ > 1 → softer (more uniform attention).
        """
        self.num_heads   = num_heads
        self.head_dim    = head_dim
        self.temperature = temperature

    # ── public API ────────────────────────────────────────────────────────────

    def sharpen(self, attn_probs: torch.Tensor) -> torch.Tensor:
        """
        Sharpen attention probabilities using temperature scaling.

        Parameters
        ----------
        attn_probs : (B, heads, N, N)  current softmax attention weights

        Returns
        -------
        desired_attn : (B, heads, N, N)  sharpened distribution A*
        """
        log_attn = attn_probs.log().clamp(min=-10)
        return F.softmax(log_attn / self.temperature, dim=-1)

    def compute_targets(
        self,
        attn_probs: torch.Tensor,
        Q: torch.Tensor,
        K: torch.Tensor,
        t_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute debiased targets for Q, K, and V.

        Parameters
        ----------
        attn_probs : (B, heads, N, N)  current attention probabilities (detached)
        Q          : (B, N, D)         current Q activations (detached)
        K          : (B, N, D)         current K activations (detached)
        t_hidden   : (B, N, D)         top-down content target (for V)

        Returns
        -------
        Q_target : (B, N, D)
        K_target : (B, N, D)
        V_target : (B, N, D)   identical to t_hidden
        """
        B, N, D = t_hidden.shape
        nh, dh  = self.num_heads, self.head_dim

        # ── Step 1: desired attention & logits ────────────────────────────────
        desired_attn   = self.sharpen(attn_probs)                         # (B, h, N, N)
        desired_logits = desired_attn.log().clamp(min=-10) * math.sqrt(dh) # (B, h, N, N)

        # ── Step 2: Q target ──────────────────────────────────────────────────
        K_heads        = K.reshape(B, N, nh, dh).transpose(1, 2)          # (B, h, N, dh)
        Q_target_heads = desired_logits @ K_heads                          # (B, h, N, dh)
        Q_target       = Q_target_heads.transpose(1, 2).reshape(B, N, D)

        rms_q  = Q.pow(2).mean().sqrt().clamp(min=1e-8)
        rms_qt = Q_target.pow(2).mean().sqrt().clamp(min=1e-8)
        Q_target = Q_target * (rms_q / rms_qt)

        # ── Step 3: K target ──────────────────────────────────────────────────
        Q_heads        = Q.reshape(B, N, nh, dh).transpose(1, 2)          # (B, h, N, dh)
        K_target_heads = desired_logits.transpose(-2, -1) @ Q_heads        # (B, h, N, dh)
        K_target       = K_target_heads.transpose(1, 2).reshape(B, N, D)

        rms_k  = K.pow(2).mean().sqrt().clamp(min=1e-8)
        rms_kt = K_target.pow(2).mean().sqrt().clamp(min=1e-8)
        K_target = K_target * (rms_k / rms_kt)

        # ── Step 4: V target = content signal unchanged ───────────────────────
        V_target = t_hidden

        return Q_target, K_target, V_target

    def __repr__(self) -> str:
        return (f"AttentionDebiaser(num_heads={self.num_heads}, "
                f"head_dim={self.head_dim}, temperature={self.temperature})")


# ═══════════════════════════════════════════════════════════════════════════════
# Minimal usage demo
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    torch.manual_seed(0)
    B, N, D, h = 4, 65, 384, 6
    dh = D // h

    # ── GramMemory demo ───────────────────────────────────────────────────────
    print("=" * 50)
    print("GramMemory demo")
    print("=" * 50)

    mem = GramMemory(dim=D, decay=0.95)

    for batch in range(3):
        X = torch.randn(D, B * N)   # (Din, M)
        T = torch.randn(10, B * N)  # (Dout, M)  e.g. head update
        H = mem.update(X)
        dW = mem.ridge_solve(X, T, C=1.0)
        print(f"  batch {batch}: H diag mean = {H.diagonal().mean():.4f} | "
              f"dW norm = {dW.norm():.4f}")

    mem.reset()
    print(f"  After reset: H = {mem.H}")
    print()

    # ── AttentionDebiaser demo ────────────────────────────────────────────────
    print("=" * 50)
    print("AttentionDebiaser demo")
    print("=" * 50)

    debiaser = AttentionDebiaser(num_heads=h, head_dim=dh, temperature=0.5)

    # Simulate attention probs, Q, K, and a top-down target
    raw_scores = torch.randn(B, h, N, N)
    attn_probs = F.softmax(raw_scores, dim=-1)   # (B, h, N, N)
    Q          = torch.randn(B, N, D)
    K          = torch.randn(B, N, D)
    t_hidden   = torch.randn(B, N, D)

    Q_tgt, K_tgt, V_tgt = debiaser.compute_targets(attn_probs, Q, K, t_hidden)

    print(f"  Q_target  shape: {tuple(Q_tgt.shape)} | "
          f"rms: {Q_tgt.pow(2).mean().sqrt():.4f} (Q rms: {Q.pow(2).mean().sqrt():.4f})")
    print(f"  K_target  shape: {tuple(K_tgt.shape)} | "
          f"rms: {K_tgt.pow(2).mean().sqrt():.4f} (K rms: {K.pow(2).mean().sqrt():.4f})")
    print(f"  V_target  shape: {tuple(V_tgt.shape)} | "
          f"same as t_hidden: {torch.equal(V_tgt, t_hidden)}")
    print()
    print(f"  {debiaser}")
    print(f"  {mem}")
