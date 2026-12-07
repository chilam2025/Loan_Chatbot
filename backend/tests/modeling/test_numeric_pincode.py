def test_numeric_pincode_matches_text_pincode():
    """A pincode saved as 502110.0 (Excel, float column) is read as 502110."""
    import pandas as pd

    from abc_credit.modeling.adaptive_model import PrepareAdaptive

    text = PrepareAdaptive().transform(pd.DataFrame({"Pincode": ["502110"]}))
    number = PrepareAdaptive().transform(pd.DataFrame({"Pincode": [502110.0]}))
    pd.testing.assert_frame_equal(text, number)
    assert number.loc[0, "pin3"] == "502"
