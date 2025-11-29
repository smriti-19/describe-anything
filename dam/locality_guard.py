from transformers import LogitsProcessor
from typing import List, Optional
import torch

class AttentionTracker:
    """
    Stores attention maps during generation.
    For now we only keep the latest one to inspect shapes.
    """
    def __init__(self) -> None:
        self._history: List[torch.Tensor] = []

    def clear(self) -> None:
        self._history.clear()

    def record(self, attn: torch.Tensor) -> None:
        if attn is None:
            return
        # store on CPU to avoid keeping lots of GPU memory
        self._history.append(attn.detach())

    def latest(self) -> Optional[torch.Tensor]:
        if not self._history:
            return None
        return self._history[-1]


"""class LocalityGuardProcessor(LogitsProcessor):
    
    Phase-1 LocalityGuard:
    - Currently a no-op logits processor used to test wiring.
    - Later we'll add a real penalty based on off-region attention.
    
    def __init__(self, lambda_penalty: float = 0.0):
        super().__init__()
        self.lambda_penalty = float(lambda_penalty)

    def __call__(self, input_ids, scores):
        # Debug: comment out later when you're sure it's working
        #print(f"[LocalityGuard] called: input_ids={input_ids.shape}, scores={scores.shape}")
        return scores"""

"""class LocalityGuardProcessor(LogitsProcessor):
    
    Phase 2 LocalityGuard:
    - Still a no-op on scores.
    - Reads latest cross-attention from AttentionTracker and prints shapes.
    
    def __init__(self, lambda_penalty: float = 0.0,
                 tracker: Optional[AttentionTracker] = None):
        super().__init__()
        self.lambda_penalty = float(lambda_penalty)
        self.tracker = tracker

    def __call__(self, input_ids: torch.LongTensor,
                 scores: torch.FloatTensor) -> torch.FloatTensor:
        attn = self.tracker.latest() if self.tracker is not None else None

        if attn is not None:
            # attn is typically [B, H, Q, K] or [H, Q, K]
            print("[LocalityGuard] attn shape:", tuple(attn.shape))

        # you can keep or comment out the old debug print
        # print(f"[LocalityGuard] called: input_ids={input_ids.shape}, scores={scores.shape}")
        return scores"""

class LocalityGuardProcessor(LogitsProcessor):
    """def __init__(
        self,
        lambda_penalty: float = 0.0,
        tracker: Optional[AttentionTracker] = None,
    ):
        super().__init__()
        self.lambda_penalty = float(lambda_penalty)
        self.tracker = tracker
   
        self.metrics = {
            "lambda": [],
            "leakage": [],
        }"""

    def __init__(
        self,
        lambda_penalty: float = 0.0,
        tracker: Optional[AttentionTracker] = None,
        region_mask: Optional[torch.Tensor] = None,  # [K] bool
        safe_token_ids: Optional[List[int]] = None,
        leakage_threshold: float = 0.8,
    ):
        super().__init__()
        self.lambda_penalty = float(lambda_penalty)
        self.tracker = tracker
        self.region_mask = region_mask
        self.safe_token_ids = safe_token_ids or []
        self.leakage_threshold = float(leakage_threshold)

        self.metrics = {
            "lambda": [],
            "leakage": [],
        }

    def reset_metrics(self):
        self.metrics["lambda"].clear()
        self.metrics["leakage"].clear()

    def compute_leakage(self, attn_vec: torch.Tensor, region_mask: torch.Tensor) -> torch.Tensor:
        """
        attn_vec: attention over patches, shape [T, K] or [K]
        region_mask: bool tensor of shape [K], True = inside region
        returns: scalar leakage (torch scalar)
        """
        # ensure [T, K]
        if attn_vec.dim() == 1:
            # [K] -> [1, K]
            attn = attn_vec.unsqueeze(0)
        else:
            attn = attn_vec  # [T, K]

        outside = (~region_mask).float()                 # [K]
        outside_mass_per_token = (attn * outside).sum(-1)  # [T]
        leakage_scalar = outside_mass_per_token.mean()
        return leakage_scalar


    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        # no tracker or no history → no-op
        if self.tracker is None:
            return scores

        snapshot = self.tracker.latest()
        if snapshot is None:
            return scores

        if isinstance(snapshot, torch.Tensor):
            attn = snapshot
        else:
            attn = getattr(snapshot, "attn", None)

        if attn is None:
            return scores

        # We’re seeing shapes like (1, 1, 2560). Be robust:
        #   [B, H, K]  → avg over heads → [B, K]
        #   [B, K]     → leave as-is
        if attn.dim() == 3:
            # [B, H, K] → [B, K]
            attn_vec = attn.mean(dim=1)
        elif attn.dim() == 2:
            # [B, K]
            attn_vec = attn
        else:
            # anything weird → skip
            return scores

        # Now attn_vec is [B, K]. Normalize over K so it’s a prob. dist.
        attn_vec = torch.nn.functional.softmax(attn_vec, dim=-1)
        B, K = attn_vec.shape

        if not hasattr(self, "_debug_printed"):
            print("[LG] input_ids shape:", input_ids.shape)   # (B, T)
            print("[LG] attn_vec shape:", attn_vec.shape)     # (B, K)
            self._debug_printed = True

        if self.region_mask is None:
    # fallback: treat everything as inside, leakage ~0
            region_mask = torch.ones(K, dtype=torch.bool, device=attn_vec.device)
        else:
            region_mask = self.region_mask.to(attn_vec.device)
            if region_mask.numel() != K:
        # shape mismatch, safest is to skip
                return scores

        inside = attn_vec[:, region_mask].sum(dim=-1)
        outside = attn_vec[:, ~region_mask].sum(dim=-1)
        leakage = outside / (inside + outside + 1e-6)

        # record metrics (mean over batch)
        self.metrics["lambda"].append(float(self.lambda_penalty))
        self.metrics["leakage"].append(float(leakage.mean().item()))

        # Guard against NaNs / infs
        if not torch.isfinite(leakage).all():
            return scores

        # If leakage is below threshold, don't interfere
        if leakage.item() < self.leakage_threshold:
            return scores


        # Subtract λ * leakage from logits, broadcasting over vocab
        # scores: [B, vocab_size]
        lambda_penalty = float(self.lambda_penalty)
        if lambda_penalty == 0.0:
            return scores

        lambda_penalty = min(lambda_penalty, 4.0)

        # Subtract λ * leakage from all logits, broadcast over vocab
        #scores = scores - lambda_penalty * leakage.unsqueeze(-1)
        
       # Simple fake content-word mask
       # Just to FORCE score differences so we can see effect
        #penalty_mask = torch.zeros_like(scores)     # [B, vocab_size]
        #penalty_mask[:, 2000:30000] = 1             # assume these are "descriptive words"

        vocab_size = scores.size(-1)
        penalty_mask = torch.ones_like(scores)
        for tid in self.safe_token_ids:
            if 0 <= tid < vocab_size:
                penalty_mask[:, tid] = 0

        #scores = scores - lambda_penalty * leakage.unsqueeze(-1) * penalty_mask

        # Scale leakage to [0, 1] over [threshold, 1]
        excess = (leakage - self.leakage_threshold).clamp(min=0.0)
        scaled = excess / max(1.0 - self.leakage_threshold, 1e-6)  # in [0,1]
        effective_lambda = lambda_penalty * scaled
        scores = scores - effective_lambda.unsqueeze(-1) * penalty_mask


        # Debug print (optional, you can comment this out later)
        print("[LocalityGuard] leakage:", leakage.detach().cpu().tolist())

        return scores


