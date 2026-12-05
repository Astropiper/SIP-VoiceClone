"""Loss for valid log-Mel frames and within-clip signed changes."""
import torch
from torch.nn.functional import l1_loss


WEIGHTS = (0.0, 0.1, 0.3, 1.0)


def delta_objective(prediction, target, valid, weight):
    """Return total, Mel L1, adjacent Delta L1, valid frames, valid pairs.

    ``valid`` is a boolean [batch, time] mask. A one-frame clip contributes to
    Mel but not Delta. A batch without any valid pair is rejected for all arms.
    """
    if weight not in WEIGHTS:
        raise ValueError(f'Unsupported delta weight: {weight}')
    if prediction.shape != target.shape or prediction.ndim != 3 or valid.shape != prediction.shape[:2]:
        raise ValueError('Incompatible Mel shapes or mask')
    if not torch.isfinite(prediction).all():
        raise FloatingPointError('Decoder produced non-finite Mel values')
    pairs = valid[:, 1:] & valid[:, :-1]
    counts = torch.stack((valid.sum(), pairs.sum()))
    frames, pair_count = counts.tolist()
    if not pair_count:
        raise ValueError('No valid adjacent Mel frame pairs')
    error = l1_loss(prediction, target, reduction='none').mean(dim=-1)
    mel = error.masked_fill(~valid, 0).sum() / counts[0]
    # Keep the zero arm's optimization graph exactly Mel-only. Compute its
    # diagnostic term nonetheless, using the same arithmetic as the other arms.
    delta_prediction = (prediction if weight else prediction.detach()).diff(dim=1)
    delta_error = l1_loss(delta_prediction, target.diff(dim=1), reduction='none').mean(dim=-1)
    delta = delta_error.masked_fill(~pairs, 0).sum() / counts[1]
    total = mel + weight * delta if weight else mel
    if not torch.isfinite(torch.stack((total.detach(), mel.detach(), delta.detach()))).all():
        raise FloatingPointError('Non-finite Mel or Delta loss')
    return total, mel, delta, frames, pair_count
