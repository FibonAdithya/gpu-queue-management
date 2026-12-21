from gpuqueue.remote.reports import check_title, report_id

S1 = "11111111-1111-4111-8111-111111111111"
SX = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
S2 = "22222222-2222-4222-8222-222222222222"


def test_report_id_is_stable_and_case_insensitive_in_session():
    a = report_id(S1.upper(), "warmup ablation")
    assert a == report_id(S1, "warmup ablation")
    # pinned: the board computes the same id independently, so the formula
    # (lowercase sid, "\n" separator, first 12 hex digits) must not drift
    assert a == "a44420a6d80c"
    assert a != report_id(S1, "warmup ablation 2")
    assert a != report_id(S2, "warmup ablation")


def test_check_title():
    assert check_title("lr sweep, 3 seeds \"v2\" — naïve $X") is None
    assert check_title("") is not None
    assert check_title("a" * 81) is not None
    assert check_title("a" * 80) is None
    assert check_title("two\nlines") is not None
    assert check_title("tab\there") is not None
    assert check_title("   ") is not None


def test_report_id_lowercases_a_session_id_with_hex_letters():
    # catches: dropping .lower(); S1 has no letters, so it cannot show this
    assert report_id(SX.upper(), "warmup ablation") == report_id(SX, "warmup ablation")
    assert report_id(SX, "warmup ablation") == "34318d526358"
