from idguard.detectors import aadhaar, dob, pan, phone
from idguard.ocr import Line, Word
from idguard.validators import verhoeff_check_digit


def make_line(text, x0=100, y0=50, char_w=10, h=20):
    """Fake OCR line: every character is `char_w` pixels wide."""
    words, x = [], x0
    for token in text.split(" "):
        words.append(Word(token, (x, y0, x + char_w * len(token), y0 + h)))
        x += char_w * (len(token) + 1)
    return Line(words)


def valid_aadhaar():
    body = "29876543210"
    n = body + verhoeff_check_digit(body)
    return f"{n[:4]} {n[4:8]} {n[8:]}"


def test_aadhaar_valid_found_with_box_on_the_number_only():
    num = valid_aadhaar()
    line = make_line(f"Number {num} end")
    (m,) = aadhaar.detect([line])
    assert m.score == 1.0
    assert m.text == num
    assert m.box[0] == 100 + 10 * len("Number ")      # starts where the number starts
    assert m.box[2] == m.box[0] + 10 * len(num) + 1    # ...and stops where it stops


def test_aadhaar_ocr_letter_confusion_still_found():
    num = valid_aadhaar().replace("0", "O")
    assert len(aadhaar.detect([make_line(num)])) == 1


def test_aadhaar_bad_checksum_masked_only_when_not_strict():
    line = make_line("2987 6543 2109")  # wrong check digit
    assert aadhaar.detect([line])[0].score == 0.5
    assert aadhaar.detect([line], strict=True) == []


def test_aadhaar_ignores_longer_digit_runs():
    assert aadhaar.detect([make_line("order 2987654321098765")]) == []


def test_pan_exact_and_ocr_fixed():
    assert pan.detect([make_line("ABCPD1234E")])[0].score == 1.0
    fixed = pan.detect([make_line("ABCPDI234E")])      # 'I' read instead of '1'
    assert fixed and fixed[0].score == 0.8


def test_pan_rejects_wrong_holder_type_and_shape():
    assert pan.detect([make_line("ABCXD1234E")]) == []
    assert pan.detect([make_line("HELLOWORLD")]) == []


def test_phone_variants():
    for t in ["9876543210", "+91 9876543210", "98765 43210"]:
        assert len(phone.detect([make_line(t)])) == 1, t
    assert phone.detect([make_line("5876543210")]) == []   # must start 6-9


def test_phone_does_not_fire_on_aadhaar():
    assert phone.detect([make_line(valid_aadhaar())]) == []


def test_dob():
    assert len(dob.detect([make_line("DOB: 04/08/1998")])) == 1
    assert dob.detect([make_line("31/13/1998")]) == []
