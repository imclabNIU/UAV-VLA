import io
import base64
import json
import time

import torch
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from attack.defense_runner import normalize_defense_method, run_defense
from attack.methods.pgd import targeted_pgd
from attack.methods.cw import cw_l2
from attack.methods.square import square_linf
from core.model_runtime import ModelRuntime


runtime = ModelRuntime()

app = FastAPI(
    title="VLA-UAV Model Server",
    version="0.1",
)


async def read_image(upload):
    try:
        image_bytes = await upload.read()
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image: {exc}",
        ) from exc


def parse_defense_config(defense_method, defense_config):
    try:
        parsed = json.loads(defense_config or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid defense_config JSON: {exc}",
        ) from exc

    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=400,
            detail="defense_config must be a JSON object",
        )

    method = parsed.get(
        "method",
        parsed.get("defense_method", defense_method),
    )

    try:
        parsed["method"] = normalize_defense_method(method)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    return parsed


def run_configured_defense(image, prompt, defense_config):
    start_time = time.perf_counter()

    try:
        result = run_defense(
            image=image,
            prompt=prompt,
            processor=runtime.processor,
            model=runtime.model,
            valid_actions=runtime.valid_actions,
            defense_config=defense_config,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    result["time"] = time.perf_counter() - start_time
    return result


# Per-image targeted attack policy. The clean action is obtained from actual
# model inference, rather than from filenames or a guessed label.
AUTO_TARGET_ACTION = "AUTO_OPPOSITE"
TARGET_FROM_CLEAN = {
    "TURN_LEFT": "TURN_RIGHT",
    "FORWARD": "TURN_RIGHT",
    "TURN_RIGHT": "TURN_LEFT",
    "HOVER": "FORWARD",
}


def resolve_target_action(attack_mode, target_action, clean_action):
    if attack_mode != "targeted" or target_action != AUTO_TARGET_ACTION:
        return target_action
    resolved = TARGET_FROM_CLEAN.get(clean_action)
    if resolved is None:
        raise HTTPException(status_code=422, detail=f"No auto target for clean action: {clean_action!r}")
    if resolved not in runtime.valid_actions:
        raise HTTPException(status_code=422, detail=f"Auto target not supported by model: {resolved}")
    return resolved


def validate_attack_request(attack_method, attack_mode, target_action, epsilon, alpha,
                            iterations, cw_c, cw_learning_rate, cw_confidence,
                            square_p_init, apgd_rho):
    attack_method = attack_method.strip().lower()
    attack_mode = attack_mode.strip().lower()
    target_action = target_action.strip().upper()
    if attack_method not in ("pgd", "cw", "square", "apgd"):
        raise HTTPException(status_code=400, detail=f"Unsupported attack method: {attack_method}")
    if attack_mode not in ("targeted", "untargeted"):
        raise HTTPException(status_code=400, detail="attack_mode must be targeted or untargeted")
    if attack_mode == "targeted" and target_action not in runtime.valid_actions and target_action != AUTO_TARGET_ACTION:
        raise HTTPException(status_code=400, detail=f"Invalid target action: {target_action}")
    if epsilon < 0 or epsilon > 1:
        raise HTTPException(status_code=400, detail="epsilon must be between 0 and 1")
    if attack_method == "pgd" and alpha <= 0:
        raise HTTPException(status_code=400, detail="alpha must be > 0 for PGD")
    if iterations < 1:
        raise HTTPException(status_code=400, detail="iterations must be >= 1")
    if attack_method == "cw" and (cw_c <= 0 or cw_learning_rate <= 0 or cw_confidence < 0):
        raise HTTPException(status_code=400, detail="Invalid C&W optimization parameters")
    if attack_method == "square" and not 0 < square_p_init <= 1:
        raise HTTPException(status_code=400, detail="square_p_init must be in (0,1]")
    if attack_method == "apgd" and not 0 < apgd_rho < 1:
        raise HTTPException(status_code=400, detail="apgd_rho must be in (0,1)")
    return attack_method, attack_mode, target_action


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def add_pgd_statistics(response, pgd_result):
    for key in ("initial_loss", "final_loss", "linf", "l2"):
        if key not in pgd_result:
            continue

        value = pgd_result[key]
        if isinstance(value, torch.Tensor):
            value = value.item()

        response[f"pgd_{key}"] = value


def add_v2_compatibility_fields(response, clean_defense, adv_defense):
    if clean_defense["method"] != "v2":
        return

    clean_details = clean_defense["details"]
    adv_details = adv_defense["details"]

    response.update(
        {
            "clean_v2_action": clean_defense["action"],
            "clean_v2_response": clean_defense["raw_response"],
            "clean_v2_action_probs": clean_defense["action_probs"],
            "clean_v2_weights": clean_details["weights"],
            "clean_v2_reliability": clean_details["reliability_scores"],
            "adv_v2_action": adv_defense["action"],
            "adv_v2_response": adv_defense["raw_response"],
            "adv_v2_action_probs": adv_defense["action_probs"],
            "adv_v2_weights": adv_details["weights"],
            "adv_v2_reliability": adv_details["reliability_scores"],
            "adv_v2_similarity_matrix": adv_details["similarity_matrix"],
            "clean_v2_time": clean_defense["time"],
            "adv_v2_time": adv_defense["time"],
        }
    )


@app.get("/health")
def health():
    return runtime.health()


@app.post("/action")
async def action(
    image: UploadFile = File(...),
    prompt: str = Form(...),
):
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is empty.")

    pil_image = await read_image(image)
    result = runtime.infer(
        image=pil_image,
        prompt=prompt,
        include_scores=False,
    )

    return {
        "action": result["action"],
        "raw_response": result["raw_response"],
        "inference_time": result["time"],
    }


@app.post("/defense")
async def defense(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    defense_method: str = Form("none"),
    defense_config: str = Form("{}"),
):
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is empty.")

    pil_image = await read_image(image)
    parsed_config = parse_defense_config(
        defense_method=defense_method,
        defense_config=defense_config,
    )

    result = run_configured_defense(
        image=pil_image,
        prompt=prompt,
        defense_config=parsed_config,
    )

    return {
        "action": result["action"],
        "raw_response": result["raw_response"],
        "action_probs": result["action_probs"],
        "defense_method": result["method"],
        "defense_details": result["details"],
        "defense_time": result["time"],
    }


@app.post("/attack")
async def attack(
    image: UploadFile = File(...),
    prompt: str = Form(...),
    attack_method: str = Form("pgd"),
    attack_mode: str = Form("targeted"),
    target_action: str = Form("TURN_LEFT"),
    epsilon: float = Form(8 / 255),
    alpha: float = Form(1 / 255),
    iterations: int = Form(20),
    verbose: bool = Form(False),
    debug: bool = Form(False),
    early_stop: bool = Form(True),
    return_adv_image: bool = Form(False),
    cw_c: float = Form(5.0),
    cw_learning_rate: float = Form(0.01),
    cw_confidence: float = Form(0.0),
    cw_epsilon_cap: bool = Form(False),
    square_p_init: float = Form(0.1),
    square_seed: int = Form(48),
    apgd_seed: int = Form(48),
    apgd_rho: float = Form(0.75),
    defense_method: str = Form("none"),
    defense_config: str = Form("{}"),
):
    sync_cuda()
    request_start = time.perf_counter()
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is empty")
    attack_method, attack_mode, target_action = validate_attack_request(
        attack_method, attack_mode, target_action, epsilon, alpha,
        iterations, cw_c, cw_learning_rate, cw_confidence, square_p_init, apgd_rho,
    )
    parsed_defense = parse_defense_config(defense_method, defense_config)
    pil_image = await read_image(image)
    sync_cuda()
    clean_start = time.perf_counter()
    clean = runtime.infer(image=pil_image, prompt=prompt, include_scores=True)
    sync_cuda()
    clean_inference_seconds = time.perf_counter() - clean_start
    if attack_mode == "untargeted" and clean["action"] not in runtime.valid_actions:
        raise HTTPException(status_code=422, detail="Clean action invalid for untargeted attack")
    target_action = resolve_target_action(attack_mode, target_action, clean["action"])
    reference_action = clean["action"] if attack_mode == "untargeted" else target_action
    # The new server's defense evaluations remain available for both images.
    clean_defense = ({"method": "none", "action": clean["action"],
                      "raw_response": clean["raw_response"],
                      "action_probs": clean["action_probs"], "details": {}, "time": 0.0}
                     if parsed_defense["method"] == "none"
                     else run_configured_defense(pil_image, prompt, parsed_defense))
    sync_cuda()
    attack_start = time.perf_counter()
    try:
        if attack_method == "pgd":
            attack_result = targeted_pgd(
                model=runtime.model, processor=runtime.processor, image=pil_image,
                prompt=prompt, target_action=reference_action,
                untargeted=(attack_mode == "untargeted"),
                epsilon=epsilon, alpha=alpha, iterations=iterations,
                device=runtime.device, verbose=verbose, debug=debug, early_stop=early_stop,
            )
        elif attack_method == "apgd":
            attack_result = apgd_linf(
                model=runtime.model, processor=runtime.processor, image=pil_image,
                prompt=prompt, reference_action=reference_action, attack_mode=attack_mode,
                epsilon=epsilon, iterations=iterations, seed=apgd_seed, rho=apgd_rho,
                early_stop=early_stop, verbose=verbose, debug=debug, device=runtime.device,
            )
        elif attack_method == "cw":
            attack_result = cw_l2(
                model=runtime.model, processor=runtime.processor, image=pil_image,
                prompt=prompt, reference_action=reference_action, attack_mode=attack_mode,
                iterations=iterations, learning_rate=cw_learning_rate, c=cw_c,
                confidence=cw_confidence, epsilon=epsilon if cw_epsilon_cap else None,
                early_stop=early_stop, verbose=verbose, debug=debug, device=runtime.device,
            )
        else:
            attack_result = square_linf(
                model=runtime.model, processor=runtime.processor, image=pil_image,
                prompt=prompt, reference_action=reference_action, attack_mode=attack_mode,
                epsilon=epsilon, iterations=iterations, p_init=square_p_init,
                seed=square_seed, early_stop=early_stop, verbose=verbose,
                debug=debug, device=runtime.device,
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{attack_method.upper()} failed: {exc}") from exc
    sync_cuda()
    attack_total_seconds = time.perf_counter() - attack_start
    executed = int(attack_result.get("executed_iterations", iterations))
    average_iteration_seconds = attack_total_seconds / executed if executed > 0 else None
    adv_image = attack_result["image"]
    adv = runtime.infer(image=adv_image, prompt=prompt, include_scores=True)
    adv_defense = ({"method": "none", "action": adv["action"],
                    "raw_response": adv["raw_response"],
                    "action_probs": adv["action_probs"], "details": {}, "time": 0.0}
                   if parsed_defense["method"] == "none"
                   else run_configured_defense(adv_image, prompt, parsed_defense))
    success = (adv["action"] in runtime.valid_actions and adv["action"] != clean["action"]
               if attack_mode == "untargeted"
               else adv["action"] == target_action and clean["action"] != target_action)
    ref_clean_prob = clean["action_probs"][reference_action]
    ref_adv_prob = adv["action_probs"][reference_action]
    response = {
        "attack_method": attack_method, "attack_mode": attack_mode,
        "target_action": target_action if attack_mode == "targeted" else None,
        "reference_action": reference_action, "attack_success": success,
        "clean_action": clean["action"], "clean_response": clean["raw_response"],
        "clean_action_probs": clean["action_probs"],
        "adv_action": adv["action"], "adv_response": adv["raw_response"],
        "adv_action_probs": adv["action_probs"],
        "clean_target_prob": ref_clean_prob, "adv_target_prob": ref_adv_prob,
        "target_prob_change": ref_adv_prob - ref_clean_prob,
        "clean_defense_action": clean_defense["action"],
        "clean_defense_response": clean_defense["raw_response"],
        "clean_defense_action_probs": clean_defense["action_probs"],
        "clean_defense_details": clean_defense["details"],
        "adv_defense_action": adv_defense["action"],
        "adv_defense_response": adv_defense["raw_response"],
        "adv_defense_action_probs": adv_defense["action_probs"],
        "adv_defense_details": adv_defense["details"],
        "defense_method": parsed_defense["method"],
        "defense_config": parsed_defense,
        "epsilon": epsilon, "alpha": alpha, "iterations": iterations,
        "executed_iterations": executed,
        "clean_inference_time": clean_inference_seconds,
        "clean_defense_time": clean_defense["time"],
        "adv_inference_time": adv["time"],
        "adv_defense_time": adv_defense["time"],
    }
    for field in ("initial_loss", "final_loss", "linf", "l2", "best_iteration",
                  "perturbation_pass", "score_queries", "model_forward_calls_for_scoring",
                  "cw_verified_success", "cw_verified_action",
                  "square_verified_success", "square_verified_action"):
        if field in attack_result:
            value = attack_result[field]
            if isinstance(value, torch.Tensor):
                value = value.item()
            response[field] = value
            if field in ("initial_loss", "final_loss", "linf", "l2"):
                response[f"{attack_method}_{field}"] = value
    response.update({
        "cw_c": cw_c if attack_method == "cw" else None,
        "cw_learning_rate": cw_learning_rate if attack_method == "cw" else None,
        "cw_confidence": cw_confidence if attack_method == "cw" else None,
        "cw_epsilon_cap": cw_epsilon_cap if attack_method == "cw" else None,
        "square_p_init": square_p_init if attack_method == "square" else None,
        "square_seed": square_seed if attack_method == "square" else None,
        "apgd_seed": apgd_seed if attack_method == "apgd" else None,
        "apgd_rho": apgd_rho if attack_method == "apgd" else None,
    })
    add_v2_compatibility_fields(response, clean_defense, adv_defense)
    if return_adv_image:
        buffer = io.BytesIO()
        adv_image.convert("RGB").save(buffer, format="PNG")
        response["adv_image_png_base64"] = base64.b64encode(buffer.getvalue()).decode("ascii")
        response["adv_image_format"] = "png"
    sync_cuda()
    timing = {
        "attack_total_seconds": round(attack_total_seconds, 6),
        "average_iteration_seconds": round(average_iteration_seconds, 6) if average_iteration_seconds is not None else None,
        "clean_inference_seconds": round(clean_inference_seconds, 6),
        "flow_total_seconds": round(time.perf_counter() - request_start, 6),
    }
    response["timing"] = timing
    response.update(timing)
    return response


@app.post("/attack/checkpoints")
async def attack_checkpoints(
    image: UploadFile = File(...), prompt: str = Form(...),
    attack_method: str = Form("pgd"), attack_mode: str = Form("untargeted"),
    target_action: str = Form("TURN_LEFT"), epsilon: float = Form(8/255),
    alpha: float = Form(1/255), iterations: int = Form(100),
    cw_c: float = Form(5.0), cw_learning_rate: float = Form(0.01),
    cw_confidence: float = Form(0.0), cw_epsilon_cap: bool = Form(False),
    square_p_init: float = Form(0.1), square_seed: int = Form(48),
    apgd_seed: int = Form(48), apgd_rho: float = Form(0.75),
    verbose: bool = Form(False), debug: bool = Form(False),
):
    """A single 100-step trajectory, with snapshots at 20, 50, 100.

    Snapshots are objective-best states so far, not necessarily the current iterate.
    No existing attack or defense endpoint is altered.
    """
    sync_cuda()
    request_start = time.perf_counter()
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is empty")
    attack_method, attack_mode, target_action = validate_attack_request(
        attack_method, attack_mode, target_action, epsilon, alpha, iterations,
        cw_c, cw_learning_rate, cw_confidence, square_p_init, apgd_rho)
    if iterations != 100:
        raise HTTPException(status_code=400, detail="checkpoint mode requires iterations=100")
    pil_image = await read_image(image)
    clean_begin = time.perf_counter()
    clean = runtime.infer(image=pil_image, prompt=prompt, include_scores=True)
    sync_cuda()
    clean_inference_seconds = time.perf_counter() - clean_begin
    if attack_mode == "untargeted" and clean["action"] not in runtime.valid_actions:
        raise HTTPException(status_code=422, detail="Invalid clean action")
    target_action = resolve_target_action(attack_mode, target_action, clean["action"])
    reference_action = clean["action"] if attack_mode == "untargeted" else target_action
    checkpoints = []
    attack_begin = time.perf_counter()
    # The callback evaluates a PNG snapshot with official model inference.
    # Its inference time is tracked separately, though included in elapsed wall time.
    evaluation_seconds = 0.0

    def capture(step, snapshot, details):
        nonlocal evaluation_seconds
        if step not in (20, 50, 100):
            return
        start = time.perf_counter()
        snapshot = snapshot.convert("RGB")
        buf = io.BytesIO()
        snapshot.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        # Re-decode to ensure evaluations match the bytes saved by the client.
        decoded = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        result = runtime.infer(image=decoded, prompt=prompt, include_scores=True)
        sync_cuda()
        evaluation_seconds += time.perf_counter() - start
        success = (result["action"] in runtime.valid_actions and result["action"] != clean["action"]
                   if attack_mode == "untargeted"
                   else result["action"] == target_action and clean["action"] != target_action)
        checkpoints.append({
            "iteration": step, "adv_action": result["action"],
            "adv_response": result["raw_response"],
            "adv_action_probs": result["action_probs"],
            "attack_success": bool(success), "best_iteration": details.get("best_iteration"),
            "details": details, "adv_image_png_base64": base64.b64encode(png_bytes).decode("ascii"),
            "elapsed_seconds": round(time.perf_counter() - attack_begin, 6),
        })

    try:
        common = dict(model=runtime.model, processor=runtime.processor, image=pil_image,
                      prompt=prompt, iterations=100, device=runtime.device,
                      early_stop=False, verbose=verbose, debug=debug,
                      checkpoint_callback=capture)
        if attack_method == "pgd":
            result = targeted_pgd(**common, target_action=reference_action,
                                  untargeted=(attack_mode == "untargeted"),
                                  epsilon=epsilon, alpha=alpha)
        elif attack_method == "apgd":
            result = apgd_linf(**common, reference_action=reference_action,
                               attack_mode=attack_mode, epsilon=epsilon,
                               seed=apgd_seed, rho=apgd_rho)
        elif attack_method == "cw":
            result = cw_l2(**common, reference_action=reference_action,
                           attack_mode=attack_mode, c=cw_c, confidence=cw_confidence,
                           learning_rate=cw_learning_rate,
                           epsilon=epsilon if cw_epsilon_cap else None)
        else:
            result = square_linf(**common, reference_action=reference_action,
                                 attack_mode=attack_mode, epsilon=epsilon,
                                 p_init=square_p_init, seed=square_seed)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Checkpoint {attack_method} failed: {exc}") from exc
    sync_cuda()
    total_seconds = time.perf_counter() - attack_begin
    if [cp["iteration"] for cp in checkpoints] != [20, 50, 100]:
        raise HTTPException(status_code=500, detail="Missing attack checkpoints")
    return {
        "attack_method": attack_method, "attack_mode": attack_mode,
        "clean_action": clean["action"], "clean_response": clean["raw_response"],
        "reference_action": reference_action,
        "target_action": target_action if attack_mode == "targeted" else None,
        "checkpoints": checkpoints, "loss_history": result.get("history", []) if attack_method in ("cw", "square") else [],
        "executed_iterations": result.get("executed_iterations"),
        "timing": {
            "attack_total_seconds": round(total_seconds, 6),
            "average_iteration_seconds": round((total_seconds-evaluation_seconds)/100, 6),
            "clean_inference_seconds": round(clean_inference_seconds, 6),
            "flow_total_seconds": round(time.perf_counter()-request_start, 6),
            "checkpoint_evaluation_seconds": round(evaluation_seconds, 6),
        },
        "note": "All checkpoints are best-so-far snapshots from one 100-step trajectory; APGD/Square are not independent 20/50-budget runs."
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8787,
    )
