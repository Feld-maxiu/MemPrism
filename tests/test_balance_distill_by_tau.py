from collections import Counter


def _record(sample_id, tau):
    q = [0.0] * 144
    q[int(tau) * 36] = 1.0
    return {"sample_id": sample_id, "q_T": q}


def test_teacher_tau_from_q_uses_tau_marginal_argmax():
    from scripts.balance_distill_by_tau import teacher_tau_from_q

    q = [0.0] * 144
    q[0 * 36 + 5] = 0.4
    q[2 * 36 + 1] = 0.3
    q[2 * 36 + 2] = 0.3
    q[3 * 36 + 7] = 0.5

    assert teacher_tau_from_q(q) == 2


def test_balance_records_by_tau_undersamples_to_equal_counts():
    from scripts.balance_distill_by_tau import balance_records_by_tau

    records = (
        [_record(f"t0-{i}", 0) for i in range(3)]
        + [_record(f"t1-{i}", 1) for i in range(2)]
        + [_record(f"t2-{i}", 2) for i in range(4)]
        + [_record(f"t3-{i}", 3) for i in range(5)]
    )

    balanced, metrics = balance_records_by_tau(records, seed=11)

    assert len(balanced) == 8
    assert Counter(item["teacher_tau"] for item in balanced) == {0: 2, 1: 2, 2: 2, 3: 2}
    assert metrics["source_counts"] == {"0": 3, "1": 2, "2": 4, "3": 5}
    assert metrics["output_counts"] == {"0": 2, "1": 2, "2": 2, "3": 2}


def test_balance_records_by_tau_can_oversample_with_replacement():
    from scripts.balance_distill_by_tau import balance_records_by_tau

    records = [_record("t0", 0), _record("t1", 1), _record("t2", 2), _record("t3", 3)]

    balanced, metrics = balance_records_by_tau(
        records,
        seed=7,
        samples_per_tau=3,
        with_replacement=True,
    )

    assert len(balanced) == 12
    assert Counter(item["teacher_tau"] for item in balanced) == {0: 3, 1: 3, 2: 3, 3: 3}
    assert metrics["with_replacement"] is True
