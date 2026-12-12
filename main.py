import io
from functools import lru_cache

import joblib
import pandas as pd
from deep_translator import GoogleTranslator
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from gtts import gTTS
from pydantic import BaseModel

app = FastAPI()

saved = joblib.load("soil_model.pkl")
model = saved["model"]
model_cols = saved["columns"]
averages = saved["averages"]
soil_averages = saved["soil_averages"]
overall_average = saved["overall_average"]
remarks = saved["remarks"]

AVERAGES_CI = {(s.lower(), c.lower()): row for (s, c), row in averages.items()}
CROP_MAP = {c[5:].lower(): c[5:] for c in model_cols if c.startswith("Crop_")}
TTS_CACHE: dict[tuple[str, str], bytes] = {}

HI_TERMS = {
    "loamy soil": "दोमट मिट्टी", "peaty soil": "पीट मिट्टी", "acidic soil": "अम्लीय मिट्टी",
    "neutral soil": "सामान्य मिट्टी", "alkaline soil": "क्षारीय मिट्टी",
    "rice": "धान", "wheat": "गेहूँ", "maize": "मक्का", "millet": "बाजरा",
    "cotton": "कपास", "sugarcane": "गन्ना", "ground nut": "मूंगफली",
    "mung bean": "मूंग", "black gram": "उड़द", "chickpea": "चना",
    "lentil": "मसूर", "kidney beans": "राजमा", "pigeon peas": "अरहर",
    "moth beans": "मोठ", "adzuki beans": "लाल लोबिया", "peas": "मटर",
    "jute": "जूट", "tea": "चाय", "coffee": "कॉफी", "rubber": "रबर",
    "tobacco": "तंबाकू", "coconut": "नारियल", "banana": "केला",
    "mango": "आम", "apple": "सेब", "grapes": "अंगूर", "orange": "संतरा",
    "papaya": "पपीता", "pomegranate": "अनार", "watermelon": "तरबूज",
    "muskmelon": "खरबूजा",
    "urea": "यूरिया (Urea)", "dap": "डीएपी खाद (DAP)",
    "muriate of potash": "पोटाश (Muriate of Potash)",
    "lime": "कृषि चूना (Lime)", "gypsum": "कृषि जिप्सम (Gypsum)",
    "water retaining fertilizer": "नमी रक्षक खाद (Water Retaining Fertilizer)",
    "compost": "जैविक कम्पोस्ट खाद", "organic fertilizer": "जैविक खाद (Organic Fertilizer)",
    "balanced npk fertilizer": "संतुलित एनपीके खाद (Balanced NPK)",
}

FERTILIZER_PLANS = {
    "Urea": {
        "en": ("High Nitrogen for Leaf & Stem Growth", "Mix compost before ploughing", "Apply half Urea 20 days after sowing", "Apply remaining Urea before flowering"),
        "hi": ("तेज़ बढ़वार और हरियाली के लिए नाइट्रोजन", "जुताई से पहले गोबर खाद मिलाएं", "बुवाई के 20 दिन बाद आधी यूरिया दें", "फूल आने से पहले शेष यूरिया डालें"),
    },
    "DAP": {
        "en": ("Phosphorus Rich for Strong Roots", "Mix full DAP dose at sowing", "Light watering for early root spread", "Add light Potash at pod stage"),
        "hi": ("मजबूत जड़ों के लिए फास्फोरस युक्त खाद", "बुवाई पर पूरी डीएपी मिलाएं", "जड़ों के लिए हल्की सिंचाई करें", "दाने या फलियां बनते समय पोटाश दें"),
    },
    "Muriate of Potash": {
        "en": ("Potassium Boost for Fruit & Grain", "Mix half Potash before sowing", "Maintain steady soil moisture", "Apply remaining Potash at flowering"),
        "hi": ("फलों और दानों के वजन के लिए पोटाश", "बुवाई से पहले आधा पोटाश मिलाएं", "मिट्टी में नमी बनाए रखें", "फूल आने पर शेष पोटाश डालें"),
    },
    "Lime": {
        "en": ("Neutralizes Soil Acidity (Raises pH)", "Spread Lime 15 days before sowing", "Irrigate to balance soil pH", "Apply normal NPK once settled"),
        "hi": ("मिट्टी की खटास कम कर पीएच सुधारे", "बुवाई से 15 दिन पहले चूना मिलाएं", "पीएच सुधार को सिंचाई करें", "मिट्टी संतुलित होने पर सामान्य खाद दें"),
    },
    "Gypsum": {
        "en": ("Reclaims Alkaline Soil & Salts", "Spread Gypsum & plough deeply", "Irrigate well to flush excess salts", "Add compost before flowering"),
        "hi": ("क्षारीय मिट्टी सुधारक और नमक कम करे", "जिप्सम फैलाकर गहरी जुताई करें", "नमक निकालने को अच्छी सिंचाई करें", "फूल से पहले जैविक खाद डालें"),
    },
    "Water Retaining Fertilizer": {
        "en": ("Locks Moisture in Dry / Sandy Soil", "Mix into topsoil before sowing", "Water lightly to lock moisture", "Mulch soil surface at flowering"),
        "hi": ("सूखी मिट्टी में नमी बनाए रखे", "बुवाई से पहले ऊपरी मिट्टी में मिलाएं", "नमी रोकने को हल्की सिंचाई करें", "फूल आने पर मिट्टी को ढकें"),
    },
    "Compost": {
        "en": ("Improves Soil Structure & Microbes", "Spread well-rotted compost early", "Top-dress around plant roots", "Light watering for nutrient release"),
        "hi": ("मिट्टी की उर्वरता और संरचना बढ़ाए", "बुवाई से पहले सड़ी कम्पोस्ट डालें", "जड़ों के पास खाद दें", "पोषण के लिए हल्की सिंचाई करें"),
    },
    "Organic Fertilizer": {
        "en": ("Slow-Release Natural Nutrition", "Mix organic manure into moist soil", "Apply liquid bio-feed at leaf stage", "Keep soil aerated until harvest"),
        "hi": ("प्राकृतिक धीमी पोषण खाद", "नमी वाली मिट्टी में जैविक खाद मिलाएं", "पत्तियों पर तरल जीवामृत दें", "कटाई तक मिट्टी भुरभुरी रखें"),
    },
    "Balanced NPK Fertilizer": {
        "en": ("Complete N-P-K Balanced Diet", "Mix basal NPK before sowing", "Side-dress during leaf growth", "Light irrigation at grain fill"),
        "hi": ("संपूर्ण एन-पी-के संतुलित आहार", "बुवाई से पहले आधार एनपीके मिलाएं", "पौधे की बढ़वार पर खाद दें", "दाने भरते समय हल्की सिंचाई करें"),
    },
}

FARM_WORDS = {
    # Hinglish
    "gehu": "wheat", "gehun": "wheat", "chawal": "rice", "dhan": "rice",
    "makka": "maize", "kapas": "cotton", "ganna": "sugarcane",
    "lal": "red", "peeli": "yellow", "kali": "black", "naram": "soft",
    "sakht": "hard", "chikni": "sticky", "retili": "sandy", "safed": "white",
    # Hindi (Devanagari)
    "गेहूँ": "wheat", "धान": "rice", "चावल": "rice", "मक्का": "maize",
    "कपास": "cotton", "गन्ना": "sugarcane", "और": "and", "मिट्टी": "soil",
    "लाल": "red", "पीली": "yellow", "काली": "black", "नरम": "soft",
    "सख्त": "hard", "चिकनी": "sticky", "रेतीली": "sandy", "सफेद": "white",
    "सूखी": "dry", "गीली": "wet", "खट्टी": "sour", "दोमट": "loam",
}

# (color, hint_en, hint_hi, baseline_ph)
SOIL_STYLE = {
    "Loamy Soil":    ("#5C3D28", "Soft, dark & crumbly", "भुरभुरी और उपजाऊ", 6.7),
    "Peaty Soil":    ("#2E2723", "Dark, spongy & moist", "गहरी नमी वाली", 5.6),
    "Acidic Soil":   ("#7D3C27", "Reddish / sour earth", "लाल / खट्टी मिट्टी", 5.2),
    "Neutral Soil":  ("#4E4135", "Balanced regular soil", "संतुलित सामान्य मिट्टी", 6.9),
    "Alkaline Soil": ("#8D8374", "Pale / white salt crust", "सफेद परत वाली क्षारीय", 8.3),
}


@lru_cache(maxsize=1000)
def translate(text: str, dest: str) -> str:
    try:
        return GoogleTranslator(source="auto", target=dest).translate(text) or text
    except Exception:
        return text


def to_hindi(text: str) -> str:
    return HI_TERMS.get(text.lower()) or translate(text, "hi")


def to_english(text: str) -> str:
    mapped = " ".join(FARM_WORDS.get(w, w) for w in text.lower().replace(",", " ").split())
    return mapped if mapped.isascii() else translate(mapped, "en").lower()


def guess_soil(desc: str):
    moisture = 18.0 if any(w in desc for w in ("dry", "sandy", "sand", "loose")) else (
               58.0 if any(w in desc for w in ("wet", "hard", "sticky", "clay")) else None)
    rules = [
        ("Acidic Soil", 5.2, ("red", "yellow", "orange", "sour", "acid")),
        ("Alkaline Soil", 8.3, ("white", "salt", "crust", "alkali")),
        ("Loamy Soil", 6.7, ("soft", "black", "dark", "crumbly", "loam")),
        ("Peaty Soil", 5.6, ("spongy", "marsh", "swamp", "peat")),
    ]
    for soil, ph, kws in rules:
        if any(w in desc for w in kws):
            return soil, ph, moisture
    return "Neutral Soil", 6.9, moisture


class FarmerInput(BaseModel):
    crop: str
    soil: str | None = None
    soil_description: str | None = None
    lang: str = "en"


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/api/options")
def options():
    soils = [
        {"value": s, "en": s, "hi": to_hindi(s),
         "color": SOIL_STYLE.get(s, ("#5C3D28", "", "", 6.9))[0],
         "hintEn": SOIL_STYLE.get(s, ("", "Soil profile", "", 6.9))[1],
         "hintHi": SOIL_STYLE.get(s, ("", "", "मिट्टी", 6.9))[2]}
        for s in soil_averages
    ]
    crops = [
        {"value": c, "en": c.title(), "hi": to_hindi(c), "icon": "🌱"}
        for c in sorted({c for _, c in averages}, key=str.lower)
    ]
    return {"soils": soils, "crops": crops}


@app.get("/api/tts")
def tts(text: str, lang: str = "hi"):
    clean = text.strip()
    if not clean:
        raise HTTPException(400, "Empty text")
    key = (clean, lang)
    if key not in TTS_CACHE:
        buf = io.BytesIO()
        gTTS(text=clean, lang=lang).write_to_fp(buf)
        TTS_CACHE[key] = buf.getvalue()
    return StreamingResponse(io.BytesIO(TTS_CACHE[key]), media_type="audio/mpeg")


@app.post("/api/predict-fertilizer")
def predict(data: FarmerInput):
    lang = data.lang if data.lang in ("en", "hi") else "en"
    crop = to_english(data.crop)
    used_ranger = bool(data.soil_description and data.soil_description.strip())

    if used_ranger:
        soil, ph, moisture = guess_soil(to_english(data.soil_description))
    else:
        soil = (data.soil or "Neutral Soil").strip()
        ph = SOIL_STYLE.get(soil, (None, None, None, None))[3]
        moisture = None

    row = AVERAGES_CI.get((soil.lower(), crop), soil_averages.get(soil, overall_average)).copy()
    if ph is not None:
        row["PH"] = ph
    if moisture is not None:
        row["Moisture"] = moisture
    row["Soil"] = soil
    row["Crop"] = CROP_MAP.get(crop, crop)

    df = pd.get_dummies(pd.DataFrame([row]), columns=["Soil", "Crop"]).reindex(columns=model_cols, fill_value=0)
    probs = model.predict_proba(df)[0]
    best = probs.argmax()
    fert = model.classes_[best]
    conf = round(float(probs[best]) * 100, 1)

    plan = FERTILIZER_PLANS.get(fert, FERTILIZER_PLANS["Balanced NPK Fertilizer"])[lang]
    return {
        "fertilizer": fert if lang == "en" else to_hindi(fert),
        "subtitle": f"{plan[0]} ({conf}%)",
        "remark": remarks[fert] if lang == "en" else translate(remarks[fert], lang),
        "stages": {"before_sowing": plan[1], "early_growth": plan[2], "flowering": plan[3]},
        "detected_soil": soil if lang == "en" else to_hindi(soil),
        "used_ranger": used_ranger,
        "ml_features": {
            "ph": round(float(row["PH"]), 1), "moisture": round(float(row["Moisture"]), 1),
            "n": round(float(row["Nitrogen"])), "p": round(float(row["Phosphorous"])),
            "k": round(float(row["Potassium"])), "confidence": conf,
        },
    }