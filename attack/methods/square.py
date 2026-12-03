"""Score-based, gradient-free L-infinity Square Attack for Gemma action selection.

This uses random square perturbation proposals, a decreasing patch-size schedule,
and query-based acceptance. Each query evaluates all four teacher-forced action
scores (four model forward passes), never computes gradients. An optional actual
model.generate() check is performed for candidate success.
"""
import math
import time
import torch
from attack.methods.pgd import (
    VALID_ACTIONS, pil_to_rgb_tensor, rgb_tensor_to_pil,
    calculate_candidate_action_scores, official_generate_action,
    calculate_perturbation_stats,
)


def _p_schedule(step, budget, p_init):
    # Widely used piecewise-decay schedule for the Square Attack patch fraction.
    scaled = int(step / max(budget, 1) * 10000)
    if scaled <= 10: factor = 1
    elif scaled <= 50: factor = 2
    elif scaled <= 200: factor = 4
    elif scaled <= 500: factor = 8
    elif scaled <= 1000: factor = 16
    elif scaled <= 2000: factor = 32
    elif scaled <= 4000: factor = 64
    elif scaled <= 6000: factor = 128
    elif scaled <= 8000: factor = 256
    else: factor = 512
    return max(p_init / factor, 1e-6)


def _score(probs, action, attack_mode):
    # Differences of log normalized candidate probabilities are equal to
    # differences of their length-normalized log-probability scores.
    ref = math.log(max(float(probs[action]), 1e-30))
    other = max(math.log(max(float(probs[a]), 1e-30)) for a in VALID_ACTIONS if a != action)
    return ref - other if attack_mode == 'targeted' else other - ref


def square_linf(model, processor, image, prompt, reference_action,
                attack_mode='untargeted', epsilon=8 / 255, iterations=200,
                p_init=0.1, seed=48, early_stop=True, verbose=False,
                debug=False, device=None, checkpoint_callback=None, checkpoint_steps=None):
    if attack_mode not in ('targeted', 'untargeted'):
        raise ValueError('attack_mode must be targeted or untargeted')
    if reference_action not in VALID_ACTIONS:
        raise ValueError('Invalid reference action: ' + str(reference_action))
    if not (0 <= epsilon <= 1):
        raise ValueError('epsilon must be in [0,1]')
    if iterations < 1 or not (0 < p_init <= 1):
        raise ValueError('iterations must be positive and p_init must be in (0,1]')
    if device is None:
        device = next(model.parameters()).device
    start = time.monotonic()
    x0 = pil_to_rgb_tensor(image, device).detach()
    _, _, height, width = x0.shape
    # CPU RNG keeps proposals reproducible across CUDA architectures.
    gen = torch.Generator(device='cpu').manual_seed(int(seed))
    # Random-sign, full epsilon initialization; initial candidate is evaluated
    # along with unperturbed input so an unsuccessful attack cannot worsen score.
    random_sign = torch.randint(0, 2, (1, 3, height, width), generator=gen,
                                dtype=torch.int8).to(device=device, dtype=x0.dtype) * 2 - 1
    initial = (x0 + epsilon * random_sign).clamp(0, 1)
    history = []
    queries = 0
    verified_success = False
    verified_action = None
    best_iteration = 0
    with torch.no_grad():
        _, base_probs = calculate_candidate_action_scores(model, processor, prompt, x0, device)
        queries += 1
        best_score = _score(base_probs, reference_action, attack_mode)
        best = x0.clone()
        _, initial_probs = calculate_candidate_action_scores(model, processor, prompt, initial, device)
        queries += 1
        initial_score = _score(initial_probs, reference_action, attack_mode)
        if initial_score > best_score:
            best, best_score = initial.clone(), initial_score
            best_iteration = 0
        for step in range(1, iterations + 1):
            patch_fraction = _p_schedule(step - 1, iterations, p_init)
            side = max(1, min(height, width, round(math.sqrt(patch_fraction * height * width))))
            top = int(torch.randint(0, height - side + 1, (1,), generator=gen).item())
            left = int(torch.randint(0, width - side + 1, (1,), generator=gen).item())
            proposal = best.clone()
            # Change all channels in a randomly located square, using new
            # RGB +/- epsilon signs (relative to original pixels).
            signs = (torch.randint(0, 2, (1, 3, 1, 1), generator=gen,
                                   dtype=torch.int8).to(device=device, dtype=x0.dtype) * 2 - 1)
            proposal[:, :, top:top+side, left:left+side] = (
                x0[:, :, top:top+side, left:left+side] + epsilon * signs
            ).clamp(0, 1)
            _, candidate_probs = calculate_candidate_action_scores(
                model, processor, prompt, proposal, device)
            queries += 1
            candidate_score = _score(candidate_probs, reference_action, attack_mode)
            accepted = candidate_score > best_score + 1e-10
            if accepted:
                best, best_score = proposal, candidate_score
                best_iteration = step
                selected_action = max(candidate_probs, key=candidate_probs.get)
                candidate_success = (selected_action == reference_action if attack_mode == 'targeted'
                                     else selected_action != reference_action)
                if candidate_success:
                    # Verify after 8-bit PNG rounding and official generation.
                    encoded = rgb_tensor_to_pil(best)
                    generated, _ = official_generate_action(
                        model, processor, encoded, prompt, device)
                    verified = (generated == reference_action if attack_mode == 'targeted'
                                else generated in VALID_ACTIONS and generated != reference_action)
                    if verified:
                        verified_success, verified_action = True, generated
                        if early_stop:
                            if verbose: print(f'Square succeeded at query {queries}', flush=True)
                            break
            # Original selection maximizes score. Expose the equivalent loss to minimize.
            candidate_loss = -candidate_score
            best_loss = -best_score
            history.append({'iteration': step, 'square_candidate_loss': candidate_loss,
                            'square_best_loss': best_loss, 'square_candidate_score': candidate_score,
                            'square_best_score': best_score, 'accepted': accepted,
                            'patch_side': side, 'score_queries': queries})
            if checkpoint_callback is not None and step in (checkpoint_steps or (20, 50, 100)):
                checkpoint_callback(step, rgb_tensor_to_pil(best), {
                    'best_iteration': best_iteration, 'score_queries': queries,
                    'score': best_score, 'verified_success': verified_success,
                    'square_candidate_loss': candidate_loss, 'square_best_loss': best_loss,
                    'loss_iteration': step, 'loss_state': 'candidate_and_best_so_far'})
            if verbose and (step == 1 or step % 10 == 0 or step == iterations):
                print(f'Square {step:04d}/{iterations} | score={best_score:.5f} '
                      f'| side={side} | accepted={accepted} | queries={queries}', flush=True)
    adv_image = rgb_tensor_to_pil(best)
    effective = pil_to_rgb_tensor(adv_image, device)
    stats = calculate_perturbation_stats(x0, effective, epsilon)
    return {'image': adv_image, 'tensor': best.detach(),
            'linf': stats['linf'], 'l2': stats['l2'],
            'mean_abs': stats['mean_abs'], 'rmse': stats['rmse'],
            'perturbation_pass': stats['perturbation_pass'],
            'best_iteration': best_iteration, 'executed_iterations': step,
            'score_queries': queries, 'model_forward_calls_for_scoring': queries * len(VALID_ACTIONS),
            'square_verified_success': verified_success,
            'square_verified_action': verified_action,
            'square_p_init': p_init, 'square_seed': seed,
            'elapsed_seconds': time.monotonic() - start, 'history': history}
