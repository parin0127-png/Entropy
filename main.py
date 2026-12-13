import io
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from gtts import gTTS
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

saved = joblib.load("soil_model.pkl")
model = saved["model"]
model_cols = saved["columns"]
averages = saved["averages"]
soil_averages = saved["soil_averages"]
overall_average = saved["overall_average"]

ALLOWED_SOILS = list(soil_averages.keys())
SOIL_CANONICAL = {s.lower(): s for s in ALLOWED_SOILS}
AVERAGES_CI = {(s.lower(), c.lower()): row for (s, c), row in averages.items()}

# Detect exact one-hot column naming from the trained model (e.g. Soil_/SOIL_, Crop_/CROP_)
SOIL_PREFIX = next((c[:5] for c in model_cols if c.lower().startswith("soil_")), "Soil_")
CROP_PREFIX = next((c[:5] for c in model_cols if c.lower().startswith("crop_")), "Crop_")
SOIL_COL = SOIL_PREFIX.rstrip("_")
CROP_COL = CROP_PREFIX.rstrip("_")
SOIL_MAP = {c[len(SOIL_PREFIX):].lower(): c[len(SOIL_PREFIX):] for c in model_cols if c.startswith(SOIL_PREFIX)}
CROP_MAP = {c[len(CROP_PREFIX):].lower(): c[len(CROP_PREFIX):] for c in model_cols if c.startswith(CROP_PREFIX)}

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
    "muriate of potash": "पोटाश (Potash)",
    "lime": "कृषि चूना (Lime)", "gypsum": "कृषि जिप्सम (Gypsum)",
    "water retaining fertilizer": "नमी रक्षक खाद",
    "compost": "जैविक कम्पोस्ट खाद", "organic fertilizer": "जैविक खाद",
    "balanced npk fertilizer": "संतुलित एनपीके खाद (NPK)",
}

SOIL_STYLE = {
    "Loamy Soil":    ("#5C3D28", "Soft, dark & crumbly", "भुरभुरी और उपजाऊ"),
    "Peaty Soil":    ("#2E2723", "Dark, spongy & moist", "गहरी नमी वाली"),
    "Acidic Soil":   ("#7D3C27", "Reddish / sour earth", "लाल / खट्टी मिट्टी"),
    "Neutral Soil":  ("#4E4135", "Balanced regular soil", "संतुलित सामान्य मिट्टी"),
    "Alkaline Soil": ("#8D8374", "Pale / white salt crust", "सफेद परत वाली क्षारीय"),
}

SURVEY_QUESTIONS = [
    {
        "id": "color",
        "en": "What color is the soil?",
        "hi": "मिट्टी का रंग कैसा है?",
        "options": [
            {"id": "red_yellow",   "en": "Reddish / Yellowish",     "hi": "लाल या पीली",          "scores": {"Acidic Soil": 3}},
            {"id": "white_crust",  "en": "Pale / White salt layer", "hi": "सफेद नमक की परत",      "scores": {"Alkaline Soil": 4}},
            {"id": "dark_black",   "en": "Dark brown / Black",      "hi": "गहरी भूरी या काली",    "scores": {"Loamy Soil": 2, "Peaty Soil": 2}},
            {"id": "normal_brown", "en": "Regular medium brown",    "hi": "सामान्य भूरी",          "scores": {"Neutral Soil": 3}},
        ],
    },
    {
        "id": "texture",
        "en": "How does it feel in your hand?",
        "hi": "हाथ में छूने पर कैसी लगती है?",
        "options": [
            {"id": "loose_sandy",    "en": "Loose & sandy",           "hi": "रेतीली और ढीली",  "scores": {"Acidic Soil": 1}, "moisture": "low"},
            {"id": "soft_crumbly",   "en": "Soft & crumbly",          "hi": "नरम और भुरभुरी",  "scores": {"Loamy Soil": 3, "Neutral Soil": 1}},
            {"id": "spongy_fibrous", "en": "Spongy & squishy",        "hi": "स्पंजी और दलदली", "scores": {"Peaty Soil": 4}, "moisture": "high"},
            {"id": "hard_sticky",    "en": "Hard, cracked or sticky", "hi": "सख्त या चिपचिपी", "scores": {"Alkaline Soil": 2, "Neutral Soil": 1}, "moisture": "high"},
        ],
    },
    {
        "id": "water",
        "en": "What happens after rain or watering?",
        "hi": "पानी देने या बारिश के बाद क्या होता है?",
        "options": [
            {"id": "drains_fast", "en": "Drains away too fast",      "hi": "पानी तुरंत बह जाता है",     "scores": {"Acidic Soil": 2}, "moisture": "low"},
            {"id": "holds_well",  "en": "Soaks in smoothly",         "hi": "नमी अच्छे से टिकती है",     "scores": {"Loamy Soil": 2, "Neutral Soil": 2}},
            {"id": "stays_soggy", "en": "Stays soggy / water pools", "hi": "पानी भरा रहता है",          "scores": {"Peaty Soil": 2, "Acidic Soil": 1}, "moisture": "high"},
            {"id": "white_dry",   "en": "Hard white crust when dry", "hi": "सूखने पर सफेद परत जमती है", "scores": {"Alkaline Soil": 3}},
        ],
    },
    {
        "id": "signs",
        "en": "What do you see on the field?",
        "hi": "खेत में कौन से लक्षण दिखते हैं?",
        "options": [
            {"id": "moss_stunted",   "en": "Moss, weeds & stunted crops",    "hi": "काई, खरपतवार और कम बढ़वार", "scores": {"Acidic Soil": 3, "Peaty Soil": 1}},
            {"id": "yellow_leaves",  "en": "Yellowing leaves / poor growth", "hi": "पत्ते पीले पड़ना",          "scores": {"Alkaline Soil": 2, "Acidic Soil": 1}},
            {"id": "healthy_growth", "en": "Earthworms & normal growth",     "hi": "केंचुए और सामान्य बढ़वार",  "scores": {"Loamy Soil": 2, "Neutral Soil": 2}},
            {"id": "marshy_smell",   "en": "Heavy wet organic / boggy",      "hi": "सड़ी हुई घास और भारी नमी",  "scores": {"Peaty Soil": 3}},
        ],
    },
]

_MOISTURE_VALS = [float(v["Moisture"]) for v in soil_averages.values()]
MOISTURE_LOW = min(_MOISTURE_VALS)
MOISTURE_HIGH = max(_MOISTURE_VALS)

UNIVERSAL_PLANS = {
    "Urea": {
        "splits": (0.20, 0.50, 0.30),
        "kg_per_acre": 45,
        "en": (
            "Boosts fast green leaf & stem growth",
            "Mix 20% Urea + well-rotted cow dung into soil before sowing",
            "Spread 50% Urea 20–25 days after sowing, then water lightly",
            "Spread remaining 30% just before flowering; stop Urea once flowers open",
            "Golden Rule: Never apply Urea on dry soil or wet leaves—always irrigate within 24 hours."
        ),
        "hi": (
            "फसल की तेज़ बढ़वार और गहरी हरियाली के लिए",
            "बुवाई से पहले 20% यूरिया और सड़ी गोबर खाद मिट्टी में मिलाएं",
            "बुवाई के 20–25 दिन बाद 50% यूरिया डालें और तुरंत हल्की सिंचाई करें",
            "फूल आने से ठीक पहले शेष 30% दें; फूल खुलने के बाद यूरिया बंद कर दें",
            "जरूरी नियम: सूखी मिट्टी या गीली पत्तियों पर यूरिया न डालें—खाद के 24 घंटे के अंदर पानी दें।"
        ),
    },
    "DAP": {
        "splits": (0.70, 0.30, 0.00),
        "kg_per_acre": 50,
        "en": (
            "Builds deep, strong roots & early tillers",
            "Drill 70% DAP deep near seed rows at sowing time",
            "Apply remaining 30% around roots at 20 days + light watering",
            "No DAP needed now—switch to plain watering & light Potash for grain fill",
            "Golden Rule: DAP does not move on its own; always bury it 2–3 inches deep near roots."
        ),
        "hi": (
            "मजबूत जड़ों और शुरूआती कल्लों के विकास के लिए",
            "बुवाई के समय 70% डीएपी बीज की लाइन के पास मिट्टी में दबाएं",
            "20 दिन बाद शेष 30% जड़ों के पास डालें और हल्का पानी दें",
            "अब डीएपी न डालें—दाने भरने के लिए केवल नियमित सिंचाई रखें",
            "जरूरी नियम: डीएपी ऊपर फेंकने से काम नहीं करती—इसे हमेशा मिट्टी में 2–3 इंच नीचे मिलाएं।"
        ),
    },
    "Muriate of Potash": {
        "splits": (0.50, 0.00, 0.50),
        "kg_per_acre": 30,
        "en": (
            "Increases grain weight, fruit sweetness & disease strength",
            "Mix 50% Potash evenly into moist soil during final ploughing",
            "Keep soil evenly moist; weed around the base of plants",
            "Apply remaining 50% Potash at flowering/fruiting + light irrigation",
            "Golden Rule: Potash protects crops against heat stress and pests—never skip the flowering dose."
        ),
        "hi": (
            "फलों की चमक, मिठास और दानों के वजन के लिए",
            "अंतिम जुताई के समय 50% पोटाश नमी वाली मिट्टी में मिलाएं",
            "खेत में समान नमी बनाए रखें और पौधों के पास निराई-गुड़ाई करें",
            "फूल और फल बनते समय शेष 50% पोटाश डालकर हल्की सिंचाई करें",
            "जरूरी नियम: पोटाश फसल को रोग और गर्मी से बचाता है—फूल आते समय इसकी खुराक जरूर दें।"
        ),
    },
    "Lime": {
        "splits": (1.00, 0.00, 0.00),
        "kg_per_acre": 200,
        "en": (
            "Removes soil sourness (acidity) so roots can absorb food",
            "Broadcast 100% Agricultural Lime 15 days before sowing & plough in",
            "Water the field well so Lime settles and balances soil pH",
            "Apply regular compost or balanced NPK once crop is established",
            "Golden Rule: Never mix Lime directly with Urea or DAP on the same day—keep a 10-day gap."
        ),
        "hi": (
            "मिट्टी की खटास (अम्लीयता) दूर कर जड़ों को ताकत देने के लिए",
            "बुवाई से 15 दिन पहले पूरा कृषि चूना खेत में फैलाकर जुताई करें",
            "खेत में अच्छी सिंचाई करें ताकि चूना मिट्टी का पीएच संतुलित कर दे",
            "पौधे जमने के बाद सामान्य गोबर खाद या एनपीके दें",
            "जरूरी नियम: चूने को कभी भी यूरिया या डीएपी के साथ मिलाकर न डालें—कम से कम 10 दिन का अंतर रखें।"
        ),
    },
    "Gypsum": {
        "splits": (0.75, 0.25, 0.00),
        "kg_per_acre": 250,
        "en": (
            "Flushes white salt crust & softens hard alkaline soil",
            "Spread 75% Gypsum before sowing, plough deep & flood-irrigate once",
            "Top-dress remaining 25% Gypsum at 25 days to keep soil soft",
            "Add 2 trolleys of organic compost before flowering for steady yield",
            "Golden Rule: Gypsum only works when followed by good watering to wash salts below root level."
        ),
        "hi": (
            "क्षारीय मिट्टी सुधारने और सफेद नमक की परत हटाने के लिए",
            "बुवाई से पहले 75% जिप्सम फैलाकर गहरी जुताई करें और भरकर पानी दें",
            "मिट्टी को नरम रखने के लिए 25 दिन बाद शेष 25% जिप्सम डालें",
            "फूल आने से पहले सड़ी गोबर/कम्पोस्ट खाद डालें",
            "जरूरी नियम: जिप्सम डालने के बाद अच्छी सिंचाई जरूरी है ताकि नमक जड़ों से नीचे बह जाए।"
        ),
    },
    "Water Retaining Fertilizer": {
        "splits": (0.70, 0.30, 0.00),
        "kg_per_acre": 15,
        "en": (
            "Holds rainwater & irrigation moisture in dry/sandy soil",
            "Mix 70% into the top 4 inches of soil right before sowing",
            "Apply 30% near root zone at 20 days & water lightly to activate gel",
            "Cover soil between rows with dry straw/mulch to stop sun evaporation",
            "Golden Rule: Always water immediately after applying so granules swell and lock moisture."
        ),
        "hi": (
            "सूखी और रेतीली मिट्टी में लंबे समय तक नमी बनाए रखने के लिए",
            "बुवाई से ठीक पहले 70% खाद ऊपरी 4 इंच मिट्टी में मिलाएं",
            "20 दिन बाद 30% जड़ों के पास डालें और हल्का पानी देकर सक्रिय करें",
            "धूप से नमी उड़ने से रोकने के लिए कतारों के बीच सूखी घास/पुआल बिछाएं",
            "जरूरी नियम: खाद डालने के तुरंत बाद सिंचाई करें ताकि दाने फूलकर नमी को पकड़ लें।"
        ),
    },
    "Compost": {
        "splits": (0.60, 0.25, 0.15),
        "kg_per_acre": 500,
        "en": (
            "Feeds soil earthworms & builds long-term natural fertility",
            "Spread 60% dark, crumbly compost across field & plough before sowing",
            "Place 25% compost as a ring around young plant stems at 25 days",
            "Add final 15% around roots before flowering + light watering",
            "Golden Rule: Only use fully decomposed, cool dark compost—fresh raw dung attracts termites."
        ),
        "hi": (
            "मिट्टी के केंचुओं को बढ़ाने और प्राकृतिक उपजाऊ शक्ति के लिए",
            "बुवाई से पहले 60% पूरी तरह सड़ी भुरभुरी कम्पोस्ट खेत में मिलाएं",
            "25 दिन बाद 25% खाद पौधों के तने के चारों ओर गोलाई में डालें",
            "फूल आने से पहले शेष 15% जड़ों के पास डालकर हल्का पानी दें",
            "जरूरी नियम: हमेशा पूरी तरह सड़ी हुई ठंडी खाद ही डालें—कच्चा गोबर दीमक और कीड़े बुलाता है।"
        ),
    },
    "Organic Fertilizer": {
        "splits": (0.50, 0.30, 0.20),
        "kg_per_acre": 250,
        "en": (
            "Gentle slow-release nutrition for chemical-free healthy harvests",
            "Mix 50% organic manure into moist soil 7 days before sowing",
            "Apply 30% near roots + liquid Jeevamrit/bio-wash at leaf stage",
            "Side-dress remaining 20% at flowering & keep soil loose",
            "Golden Rule: Apply in the evening or cloudy weather so beneficial soil microbes stay alive."
        ),
        "hi": (
            "बिना रसायन स्वस्थ और टिकाऊ पैदावार के लिए धीमा पोषण",
            "बुवाई से 7 दिन पहले 50% जैविक खाद नमी वाली मिट्टी में मिलाएं",
            "पत्तियां निकलने पर 30% जड़ों के पास दें और तरल जीवामृत का छिड़काव करें",
            "फूल आने पर शेष 20% खाद डालें और मिट्टी को भुरभुरा रखें",
            "जरूरी नियम: जैविक खाद शाम के समय डालें ताकि तेज धूप से मिट्टी के मित्र जीवाणु नष्ट न हों।"
        ),
    },
    "Balanced NPK Fertilizer": {
        "splits": (0.50, 0.25, 0.25),
        "kg_per_acre": 50,
        "en": (
            "Complete 3-in-1 diet (Roots + Leaves + Grains) for all-round growth",
            "Mix 50% NPK into soil at sowing, 2 inches away from seeds",
            "Side-dress 25% NPK 25 days after sowing & irrigate lightly",
            "Apply final 25% NPK just before flowering for full grain/fruit size",
            "Golden Rule: Keep fertilizer 2 inches away from the main stem so tender roots never burn."
        ),
        "hi": (
            "जड़, पत्तियों और दानों के संपूर्ण विकास के लिए 3-इन-1 खुराक",
            "बुवाई के समय 50% एनपीके बीज से 2 इंच दूर मिट्टी में मिलाएं",
            "बुवाई के 25 दिन बाद 25% एनपीके पौधों के पास डालकर हल्का पानी दें",
            "अच्छे दानों और फलों के लिए फूल आने से पहले शेष 25% एनपीके दें",
            "जरूरी नियम: खाद को पौधे के मुख्य तने से 2 इंच दूर डालें ताकि नाजुक जड़ें जलें नहीं।"
        ),
    },
}


def to_hindi(text: str) -> str:
    return HI_TERMS.get(text.lower(), text)


def detect_soil_from_survey(answers: dict[str, str]):
    totals = {s: 0 for s in ALLOWED_SOILS}
    moisture_votes = []

    for q in SURVEY_QUESTIONS:
        chosen = answers.get(q["id"])
        if not chosen:
            continue
        opt = next((o for o in q["options"] if o["id"] == chosen), None)
        if not opt:
            continue
        for soil_name, pts in opt["scores"].items():
            if soil_name in totals:
                totals[soil_name] += pts
        if "moisture" in opt:
            moisture_votes.append(opt["moisture"])

    best_soil = max(totals, key=totals.get)
    if totals[best_soil] == 0:
        return None, None

    moisture = None
    if moisture_votes:
        low_count = moisture_votes.count("low")
        high_count = moisture_votes.count("high")
        if low_count > high_count:
            moisture = MOISTURE_LOW
        elif high_count > low_count:
            moisture = MOISTURE_HIGH

    return best_soil, moisture


class FarmerInput(BaseModel):
    crop: str
    soil: str = ""
    survey: dict[str, str] | None = None
    lang: str = "en"


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/api/options")
def options():
    soils = [
        {
            "value": s,
            "en": s,
            "hi": to_hindi(s),
            "color": SOIL_STYLE.get(s, ("#5C3D28", "", ""))[0],
            "hintEn": SOIL_STYLE.get(s, ("", "Soil profile", ""))[1],
            "hintHi": SOIL_STYLE.get(s, ("", "", "मिट्टी"))[2],
        }
        for s in ALLOWED_SOILS
    ]
    crops = [
        {"value": c, "en": c.title(), "hi": to_hindi(c)}
        for c in sorted({c for _, c in averages}, key=str.lower)
    ]
    survey = [
        {
            "id": q["id"],
            "en": q["en"],
            "hi": q["hi"],
            "options": [{"id": o["id"], "en": o["en"], "hi": o["hi"]} for o in q["options"]],
        }
        for q in SURVEY_QUESTIONS
    ]
    return {"soils": soils, "crops": crops, "survey": survey}


@app.get("/api/tts")
def tts(text: str, lang: str = "en"):
    clean = text.strip()
    if not clean:
        raise HTTPException(400, "Empty text")

    key = (clean, lang)
    if key not in TTS_CACHE:
        try:
            buf = io.BytesIO()
            gTTS(text=clean, lang=lang, timeout=5).write_to_fp(buf)
            TTS_CACHE[key] = buf.getvalue()
        except Exception:
            raise HTTPException(503, "TTS temporarily unavailable")
    return StreamingResponse(io.BytesIO(TTS_CACHE[key]), media_type="audio/mpeg")


@app.post("/api/predict-fertilizer")
def predict(data: FarmerInput):
    lang = data.lang if data.lang in ("en", "hi") else "en"
    crop = data.crop.strip().lower()
    active_survey = {k: v for k, v in (data.survey or {}).items() if v}

    if active_survey:
        soil, moisture = detect_soil_from_survey(active_survey)
        if not soil:
            msg = (
                "कृपया मिट्टी की जांच के कम से कम एक सवाल का जवाब चुनें।"
                if lang == "hi"
                else "Please answer at least one soil check question."
            )
            raise HTTPException(status_code=400, detail=msg)
        ph = float(soil_averages[soil]["PH"])
    else:
        soil = SOIL_CANONICAL.get((data.soil or "").strip().lower(), ALLOWED_SOILS[0])
        ph = None
        moisture = None

    row = AVERAGES_CI.get((soil.lower(), crop), soil_averages.get(soil, overall_average)).copy()
    if ph is not None:
        row["PH"] = ph
    if moisture is not None:
        row["Moisture"] = moisture
    row[SOIL_COL] = SOIL_MAP.get(soil.lower(), soil)
    row[CROP_COL] = CROP_MAP.get(crop, crop)

    df = pd.get_dummies(pd.DataFrame([row]), columns=[SOIL_COL, CROP_COL]).reindex(columns=model_cols, fill_value=0)
    probs = model.predict_proba(df)[0]
    best = probs.argmax()
    fert = model.classes_[best]
    conf = round(float(probs[best]) * 100, 1)

    entry = UNIVERSAL_PLANS.get(fert, UNIVERSAL_PLANS["Balanced NPK Fertilizer"])
    copy = entry[lang]

    return {
        "fertilizer": fert if lang == "en" else to_hindi(fert),
        "subtitle": f"{copy[0]} ({conf}%)",
        "remark": copy[4],
        "stages": {
            "before_sowing": copy[1],
            "early_growth": copy[2],
            "flowering": copy[3],
        },
        "dosage": {
            "kg_per_acre": entry["kg_per_acre"],
            "splits": list(entry["splits"]),
        },
        "detected_soil": soil if lang == "en" else to_hindi(soil),
        "ml_features": {
            "ph": round(float(row["PH"]), 1),
            "moisture": round(float(row["Moisture"]), 1),
            "n": round(float(row["Nitrogen"])),
            "p": round(float(row["Phosphorous"])),
            "k": round(float(row["Potassium"])),
            "confidence": conf,
        },
    }