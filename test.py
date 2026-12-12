import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from fastapi.testclient import TestClient
from main import AVERAGES_CI, CROP_MAP, SOIL_STYLE, app, model, model_cols, overall_average, soil_averages

client = TestClient(app)


def expected_from_model(soil: str, crop: str, ph: float | None, moisture: float | None = None) -> str:
    row = AVERAGES_CI.get((soil.lower(), crop.lower()), soil_averages.get(soil, overall_average)).copy()
    if ph is not None:
        row["PH"] = ph
    if moisture is not None:
        row["Moisture"] = moisture
    row["Soil"] = soil
    row["Crop"] = CROP_MAP.get(crop.lower(), crop)
    df = pd.get_dummies(pd.DataFrame([row]), columns=["Soil", "Crop"]).reindex(columns=model_cols, fill_value=0)
    return model.classes_[model.predict_proba(df)[0].argmax()]


def test_full_matrix():
    opt = client.get("/api/options").json()
    soils = [s["value"] for s in opt["soils"]]
    crops = [c["value"] for c in opt["crops"]]

    total = 0
    matched = 0
    seen_count = 0
    unseen_count = 0
    fert_distribution = {}

    for soil in soils:
        ph = SOIL_STYLE.get(soil, (None, None, None, None))[3]
        for crop in crops:
            total += 1
            is_seen = (soil.lower(), crop.lower()) in AVERAGES_CI
            seen_count += int(is_seen)
            unseen_count += int(not is_seen)

            res = client.post("/api/predict-fertilizer", json={"soil": soil, "crop": crop, "lang": "en"})
            assert res.status_code == 200, f"Crash on {soil} + {crop}: {res.text}"
            got = res.json()["fertilizer"]
            want = expected_from_model(soil, crop, ph)
            assert got == want, f"Mismatch on {soil} + {crop}: got {got}, want {want}"

            matched += 1
            fert_distribution[got] = fert_distribution.get(got, 0) + 1

    print(f"[PASS] Full Matrix ({total} combos: {seen_count} seen, {unseen_count} unseen) -> {matched}/{total} exact ML matches")
    print("       Predicted class spread:", fert_distribution)


def test_adversarial_inputs():
    cases = [
        ("Noisy Hinglish + punctuation", {"crop": "  GeHu,, ", "soil_description": "  LaL,, MiTtI!! 🌱 ", "lang": "en"}, "Acidic Soil", None),
        ("Dry sandy acidic combo", {"crop": "rice", "soil_description": "very dry sandy red soil", "lang": "en"}, "Acidic Soil", 18.0),
        ("Wet sticky alkaline crust", {"crop": "cotton", "soil_description": "wet sticky white salt crust", "lang": "en"}, "Alkaline Soil", 58.0),
        ("Native Hindi + moisture", {"crop": "धान", "soil_description": "काली और नरम मिट्टी", "lang": "hi"}, "दोमट मिट्टी", None),
        ("Unknown crop fallback", {"soil": "Loamy Soil", "crop": "dragonfruit_xyz", "lang": "en"}, "Loamy Soil", None),
        ("Unknown soil fallback", {"soil": "Martian Red Dust", "crop": "rice", "lang": "en"}, "Martian Red Dust", None),
        ("Blank crop & soil", {"soil": "", "crop": "   ", "lang": "en"}, "Neutral Soil", None),
        ("Invalid language code", {"soil": "Peaty Soil", "crop": "grapes", "lang": "xx"}, "Peaty Soil", None),
        ("SQLi / XSS string safety", {"soil": "Neutral Soil", "crop": "<script>alert(1)</script>; DROP TABLE--", "lang": "en"}, "Neutral Soil", None),
        ("1000-char description spam", {"crop": "maize", "soil_description": "soft black loam " * 70, "lang": "en"}, "Loamy Soil", None),
    ]

    for label, payload, exp_soil, exp_moisture in cases:
        res = client.post("/api/predict-fertilizer", json=payload)
        assert res.status_code == 200, f"[{label}] Failed with {res.status_code}: {res.text}"
        body = res.json()
        assert body["detected_soil"] == exp_soil, f"[{label}] Expected soil '{exp_soil}', got '{body['detected_soil']}'"
        if exp_moisture is not None:
            assert body["ml_features"]["moisture"] == exp_moisture, f"[{label}] Moisture mismatch"
        assert body["fertilizer"] and body["stages"]["before_sowing"], f"[{label}] Missing output fields"
        print(f"[PASS] {label:30} -> {body['detected_soil']} | {body['fertilizer']} ({body['ml_features']['confidence']}%)")


def test_tts_and_bad_requests():
    bad_tts = client.get("/api/tts", params={"text": "   ", "lang": "hi"})
    assert bad_tts.status_code == 400, f"Expected 400 for empty TTS, got {bad_tts.status_code}"

    long_hi = "कृषि जिप्सम। क्षारीय मिट्टी सुधारक। जिप्सम फैलाकर गहरी जुताई करें। नमक निकालने को अच्छी सिंचाई करें।"
    ok_tts = client.get("/api/tts", params={"text": long_hi, "lang": "hi"})
    assert ok_tts.status_code == 200 and len(ok_tts.content) > 2000, "Hindi TTS audio too small or failed"
    print(f"[PASS] TTS Edge Cases               -> Empty rejected (400), Long Hindi audio ({len(ok_tts.content)} bytes)")


def test_concurrency_and_speed():
    payloads = [
        {"soil": "Acidic Soil", "crop": "rice", "lang": "en"},
        {"soil": "Alkaline Soil", "crop": "cotton", "lang": "hi"},
        {"crop": "wheat", "soil_description": "dry sandy soil", "lang": "en"},
        {"soil": "Loamy Soil", "crop": "mango", "lang": "hi"},
        {"soil": "Peaty Soil", "crop": "grapes", "lang": "en"},
    ] * 10

    def worker(p):
        t0 = time.perf_counter()
        r = client.post("/api/predict-fertilizer", json=p)
        assert r.status_code == 200
        return (time.perf_counter() - t0) * 1000

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=10) as pool:
        latencies = list(pool.map(worker, payloads))
    total_ms = (time.perf_counter() - start) * 1000

    print(
        f"[PASS] 50 Concurrent Requests       -> Total: {total_ms:.0f}ms | "
        f"Avg: {sum(latencies)/len(latencies):.1f}ms | Max: {max(latencies):.1f}ms"
    )


if __name__ == "__main__":
    print("=== RUNNING HARD STRESS TESTS ===\n")
    test_full_matrix()
    print()
    test_adversarial_inputs()
    print()
    test_tts_and_bad_requests()
    test_concurrency_and_speed()
    print("\n=== ALL STRESS TESTS PASSED ===")