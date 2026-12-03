"""C&W L2 image attack against Gemma's four teacher-forced action candidates.

This is not PGD: it minimizes squared RGB L2 plus a margin-based CW loss.
For practicality with a 12B VLM, the strongest competing candidate is selected
with no-grad scoring and gradients are computed for only two candidate sequences.
"""
import math
import time
import torch
from attack.methods.pgd import (
    VALID_ACTIONS, pil_to_rgb_tensor, rgb_tensor_to_pil,
    build_action_inputs, calculate_target_loss, calculate_candidate_action_scores,
    official_generate_action, calculate_perturbation_stats,
)

def cw_l2(model, processor, image, prompt, reference_action, attack_mode='untargeted',
          iterations=100, learning_rate=0.01, c=5.0, confidence=0.0,
          epsilon=None, early_stop=True, verbose=False, debug=False, device=None, checkpoint_callback=None, checkpoint_steps=None):
    if attack_mode not in ('targeted', 'untargeted'):
        raise ValueError('attack_mode must be targeted or untargeted')
    if reference_action not in VALID_ACTIONS:
        raise ValueError(f'Invalid reference action: {reference_action}')
    if iterations < 1 or learning_rate <= 0 or c <= 0 or confidence < 0:
        raise ValueError('Require iterations >= 1, learning_rate > 0, c > 0, confidence >= 0')
    if epsilon is not None and not 0 <= epsilon <= 1:
        raise ValueError('epsilon must be in [0,1] or null')
    if device is None:
        device = next(model.parameters()).device
    begin = time.monotonic()
    x0 = pil_to_rgb_tensor(image, device).detach()
    # atanh inverse of x=(tanh(w)+1)/2, avoid infinities at 0/1.
    x_safe = x0.clamp(1e-6, 1 - 1e-6)
    w = torch.nn.Parameter(torch.atanh(2 * x_safe - 1))
    optimizer = torch.optim.Adam([w], lr=learning_rate)
    action_data = {a: build_action_inputs(processor, prompt, a, device) for a in VALID_ACTIONS}
    best_success = None
    best_success_l2 = float('inf')
    best_fallback = x0.detach().clone()
    best_margin = float('inf')
    best_iteration = 0
    verified_action = None
    history = []
    for step in range(1, iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        x = (torch.tanh(w) + 1) / 2
        if epsilon is not None:
            x = torch.maximum(torch.minimum(x, x0 + epsilon), x0 - epsilon).clamp(0, 1)
        # Select the current strongest competing action. Choosing a max branch
        # without gradients yields the correct local subgradient except at ties.
        with torch.no_grad():
            _, candidate_probs = calculate_candidate_action_scores(
                model, processor, prompt, x.detach(), device)
        competitor = max((a for a in VALID_ACTIONS if a != reference_action),
                         key=lambda a: candidate_probs[a])
        # Scores are mean teacher-forced log probabilities, i.e. -CE.
        # Backpropagate each component sequentially to limit peak GPU memory.
        # Use autograd.grad rather than model parameter gradients.
        ref_loss = calculate_target_loss(model, action_data[reference_action], x)
        ref_value = float(ref_loss.detach())
        ref_grad = torch.autograd.grad(ref_loss, x, retain_graph=False)[0]
        del ref_loss
        comp_loss = calculate_target_loss(model, action_data[competitor], x)
        comp_value = float(comp_loss.detach())
        comp_grad = torch.autograd.grad(comp_loss, x, retain_graph=False)[0]
        del comp_loss
        # target: competitor score - target score + k = ref_CE - comp_CE + k
        # untarget: clean score - competitor score + k = comp_CE - ref_CE + k
        sign = 1.0 if attack_mode == 'targeted' else -1.0
        margin_value = sign * (ref_value - comp_value) + confidence
        margin_grad = sign * (ref_grad - comp_grad)
        delta = x - x0
        squared_l2 = delta.square().sum()
        # Exact gradient wrt x: 2*delta + c*I(margin>0)*gradient(margin)
        total_grad_x = 2 * delta + (c * margin_grad if margin_value > 0 else 0)
        x.backward(total_grad_x)
        optimizer.step()
        del ref_grad, comp_grad, total_grad_x
        with torch.no_grad():
            test = (torch.tanh(w) + 1) / 2
            if epsilon is not None:
                test = torch.maximum(torch.minimum(test, x0 + epsilon), x0 - epsilon).clamp(0, 1)
            _, test_probs = calculate_candidate_action_scores(model, processor, prompt, test, device)
            chosen = max(test_probs, key=test_probs.get)
            changed = chosen == reference_action if attack_mode == 'targeted' else chosen != reference_action
            l2_squared = float((test - x0).square().sum())
            # Track best score margin even when the attack hasn't succeeded.
            competitor_after = max((a for a in VALID_ACTIONS if a != reference_action), key=lambda a: test_probs[a])
            p_ref = max(test_probs[reference_action], 1e-30)
            p_comp = max(test_probs[competitor_after], 1e-30)
            margin_after = (math.log(p_comp) - math.log(p_ref) if attack_mode == 'targeted'
                            else math.log(p_ref) - math.log(p_comp)) + confidence
            if margin_after < best_margin:
                best_margin = margin_after
                best_fallback = test.clone().detach()
                best_iteration = step
            if changed:
                candidate_pil = rgb_tensor_to_pil(test)
                # Always verify success with actual generation and encoded PNG.
                generated, raw = official_generate_action(model, processor, candidate_pil, prompt, device)
                verified = (generated == reference_action if attack_mode == 'targeted'
                            else generated in VALID_ACTIONS and generated != reference_action)
                if verified and l2_squared < best_success_l2:
                    best_success = test.clone().detach()
                    best_success_l2 = l2_squared
                    best_iteration = step
                    verified_action = generated
                    if early_stop:
                        break
            # Post-update objective of the current candidate, before next iteration.
            margin_loss = max(0.0, margin_after)
            cw_total_loss = l2_squared + c * margin_loss
            history.append({'iteration': step, 'cw_total_loss': cw_total_loss,
                            'cw_margin_loss': margin_loss, 'cw_l2_loss': l2_squared,
                            'margin_raw': margin_after, 'candidate_action': chosen,
                            'competitor': competitor})
            if checkpoint_callback is not None and step in (checkpoint_steps or (20, 50, 100)):
                selected_cp = best_success if best_success is not None else best_fallback
                checkpoint_callback(step, rgb_tensor_to_pil(selected_cp), {
                    'best_iteration': best_iteration, 'verified_success': best_success is not None,
                    'l2_squared': float((selected_cp - x0).square().sum()),
                    'cw_total_loss': cw_total_loss, 'cw_margin_loss': margin_loss,
                    'cw_l2_loss': l2_squared, 'loss_state': 'current_post_update',
                    'loss_iteration': step})
            if verbose and (step == 1 or step % 10 == 0 or step == iterations):
                print(f'C&W {step:04d} | L2^2={l2_squared:.6f} | margin={margin_after:.5f} | candidate={chosen}', flush=True)
    selected = best_success if best_success is not None else best_fallback
    adv_image = rgb_tensor_to_pil(selected)
    # Report perturbation metrics for the actual PNG that is returned to the client.
    effective = pil_to_rgb_tensor(adv_image, device)
    stats = calculate_perturbation_stats(x0, effective, epsilon if epsilon is not None else 1.0)
    return {'image': adv_image, 'tensor': selected.detach(), 'linf': stats['linf'],
            'l2': stats['l2'], 'mean_abs': stats['mean_abs'], 'rmse': stats['rmse'],
            'best_iteration': best_iteration, 'executed_iterations': step,
            'cw_verified_success': best_success is not None,
            'cw_verified_action': verified_action, 'cw_c': c, 'cw_confidence': confidence,
            'cw_learning_rate': learning_rate, 'cw_epsilon_cap': epsilon,
            'elapsed_seconds': time.monotonic() - begin, 'history': history}
