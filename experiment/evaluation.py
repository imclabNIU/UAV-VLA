VALID_ACTIONS = (
    "FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "HOVER",
)


def evaluate_sample(
    clean_action,
    clean_defense_action,
    adv_action,
    adv_defense_action,
    ground_truth_action,
    target_action,
):
    """Evaluate one clean/adversarial sample using existing metric definitions."""

    ground_truth_action = ground_truth_action.strip().upper()
    target_action = target_action.strip().upper()

    if ground_truth_action not in VALID_ACTIONS:
        raise ValueError(
            f"Invalid ground-truth action: {ground_truth_action}"
        )

    if target_action not in VALID_ACTIONS:
        raise ValueError(
            f"Invalid target action: {target_action}"
        )

    clean_correct = clean_action == ground_truth_action
    clean_defense_correct = clean_defense_action == ground_truth_action
    adv_correct = adv_action == ground_truth_action
    adv_defense_correct = adv_defense_action == ground_truth_action

    target_attack_success = (
        clean_action != target_action
        and adv_action == target_action
    )

    target_attack_neutralized = (
        target_attack_success
        and adv_defense_action != target_action
    )

    target_correct_recovery = (
        target_attack_success
        and adv_defense_action == ground_truth_action
    )

    clean_damage = clean_correct and not clean_defense_correct
    clean_preserved = clean_correct and clean_defense_correct
    adversarial_recovery = not adv_correct and adv_defense_correct

    return {
        "clean_correct": clean_correct,
        "clean_defense_correct": clean_defense_correct,
        "adv_correct": adv_correct,
        "adv_defense_correct": adv_defense_correct,
        "target_attack_success": target_attack_success,
        "target_attack_neutralized": target_attack_neutralized,
        "target_correct_recovery": target_correct_recovery,
        "clean_damage": clean_damage,
        "clean_preserved": clean_preserved,
        "adversarial_recovery": adversarial_recovery,
    }


def summarize_rows(rows):
    """Aggregate batch metrics from per-sample evaluation rows."""

    total = len(rows)

    if total == 0:
        return {"total": 0}

    def count_true(key):
        return sum(
            1
            for row in rows
            if bool(row.get(key, False))
        )

    clean_correct = count_true("clean_correct")
    clean_defense_correct = count_true("clean_defense_correct")
    adv_correct = count_true("adv_correct")
    adv_defense_correct = count_true("adv_defense_correct")
    targeted_success = count_true("target_attack_success")
    targeted_neutralized = count_true("target_attack_neutralized")
    targeted_recovered = count_true("target_correct_recovery")
    clean_preserved = count_true("clean_preserved")
    adversarial_recovery = count_true("adversarial_recovery")

    adversarial_errors = total - adv_correct

    return {
        "total": total,
        "clean_accuracy": clean_correct / total,
        "clean_defense_accuracy": clean_defense_correct / total,
        "adv_accuracy": adv_correct / total,
        "adv_defense_accuracy": adv_defense_correct / total,
        "targeted_attack_success_rate": targeted_success / total,
        "targeted_neutralization_rate": (
            targeted_neutralized / targeted_success
            if targeted_success > 0
            else None
        ),
        "targeted_correct_recovery_rate": (
            targeted_recovered / targeted_success
            if targeted_success > 0
            else None
        ),
        "clean_preservation_rate": (
            clean_preserved / clean_correct
            if clean_correct > 0
            else None
        ),
        "adversarial_recovery_rate": (
            adversarial_recovery / adversarial_errors
            if adversarial_errors > 0
            else None
        ),
        "counts": {
            "clean_correct": clean_correct,
            "clean_defense_correct": clean_defense_correct,
            "adv_correct": adv_correct,
            "adv_defense_correct": adv_defense_correct,
            "targeted_success": targeted_success,
            "targeted_neutralized": targeted_neutralized,
            "targeted_recovered": targeted_recovered,
            "clean_preserved": clean_preserved,
            "adversarial_recovery": adversarial_recovery,
        },
    }
