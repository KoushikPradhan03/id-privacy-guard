from idguard.validators import is_valid_aadhaar, verhoeff_check_digit, verhoeff_valid


def test_known_verhoeff_vector():
    # Classic textbook example: 236 -> check digit 3
    assert verhoeff_check_digit("236") == "3"
    assert verhoeff_valid("2363")
    assert not verhoeff_valid("2364")


def test_aadhaar_roundtrip():
    body = "29876543210"
    num = body + verhoeff_check_digit(body)
    assert is_valid_aadhaar(num)
    assert is_valid_aadhaar(f"{num[:4]} {num[4:8]} {num[8:]}")


def test_aadhaar_rejects_bad_input():
    assert not is_valid_aadhaar("123456789012")   # starts with 1
    assert not is_valid_aadhaar("2987654321")      # too short
    assert not is_valid_aadhaar("29876543210x")