"""
GreenAI Multilingual Farmer Voice-Over Advisory Engine
=======================================================
Converts crop disease diagnosis, organic remedies, smart irrigation plans,
soil nutrient status, yield forecasts, and sustainability metrics into clear,
farmer-friendly spoken scripts in the farmer's selected language (English,
Telugu, Hindi, Tamil, Kannada, Marathi) and plays real voice audio via gTTS
with a browser Web Speech API offline fallback.
"""

import hashlib
import io
import json
import re
from typing import Any, Dict, List, Optional

import streamlit as st
import streamlit.components.v1 as components

import farmer_i18n
import farmer_remedies_i18n

try:
    from gtts import gTTS
    HAS_GTTS = True
except Exception:
    HAS_GTTS = False


# Unit and abbreviation replacements so TTS and translators produce natural speech
_SPEECH_REPLACEMENTS = [
    (r"\bCO2e\b", "carbon dioxide equivalent"),
    (r"\bCO₂e\b", "carbon dioxide equivalent"),
    (r"\bN-P-K\b", "nitrogen, phosphorus, and potassium"),
    (r"\bBio-NPK\b", "bio N P K"),
    (r"\bNSKE\b", "neem seed kernel extract"),
    (r"\bFYM\b", "farmyard manure"),
    (r"\bPSB\b", "phosphate solubilizing bacteria"),
    (r"\bKMB\b", "potash mobilizing bacteria"),
    (r"\bVAM\b", "vesicular arbuscular mycorrhiza"),
    (r"\bSAR\b", "systemic acquired resistance"),
    (r"\bTYLCV\b", ""),
    (r"\bToMV\b", ""),
    (r"ml/L\b", " milliliters per liter"),
    (r"g/L\b", " grams per liter"),
    (r"g/kg\b", " grams per kilogram"),
    (r"g/plant\b", " grams per plant"),
    (r"L/ha\b", " liters per hectare"),
    (r"L/acre\b", " liters per acre"),
    (r"kg/ha\b", " kilograms per hectare"),
    (r"kg/tree\b", " kilograms per tree"),
    (r"T/ha\b", " tonnes per hectare"),
    (r"tons/ha\b", " tonnes per hectare"),
    (r"tons/acre\b", " tonnes per acre"),
    (r"mm/day\b", " millimeters per day"),
    (r"\bppm\b", "parts per million"),
    (r"°C", " degrees Celsius"),
    (r"%", " percent"),
    (r"\be\.g\.,?", "for example,"),
    (r"\s*\+\s*", " and "),
    (r"\s*&\s*", " and "),
    (r"\s*/\s*", " or "),
]


def clean_text_for_speech(text: str) -> str:
    """Normalizes agronomic abbreviations, units, and symbols for natural TTS & translation."""
    if not text:
        return ""
    cleaned = str(text)
    for pattern, repl in _SPEECH_REPLACEMENTS:
        cleaned = re.sub(pattern, repl, cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


def _simplify_disease_name(disease_name: str) -> str:
    """Extracts a clear, farmer-friendly disease name without dense Latin binomials."""
    if not disease_name:
        return "Healthy crop"
    match = re.match(r"^(.*?)\s*\(([^)]+)\)\s*$", disease_name.strip())
    if match:
        base, paren = match.group(1).strip(), match.group(2).strip()
        words = paren.split()
        if len(words) == 2 and words[0][0].isupper() and words[1][0].islower():
            return base
        if "complex" in paren.lower() or "vector:" in paren.lower() or "mechanical" in paren.lower():
            return base
    return disease_name.strip()


def _format_nutrient_advice(
    nitrogen: float,
    phosphorus: float,
    potassium: float,
    ph: float,
) -> str:
    """Builds plain-language soil nutrient and pH guidance for the farmer."""
    issues: List[str] = []
    if nitrogen < 160:
        issues.append(
            f"Nitrogen is low at {int(round(nitrogen))} parts per million, so add enriched vermicompost or Jeevamrutha."
        )
    elif nitrogen > 280:
        issues.append(
            f"Nitrogen is high at {int(round(nitrogen))} parts per million, so avoid extra nitrogen-rich inputs for now."
        )

    if phosphorus < 30:
        issues.append(
            f"Phosphorus is low at {int(round(phosphorus))} parts per million; apply rock phosphate with phosphate solubilizing bacteria."
        )

    if potassium < 150:
        issues.append(
            f"Potassium is low at {int(round(potassium))} parts per million; supplement with wood ash or potash mobilizing bacteria."
        )

    if ph < 6.0:
        issues.append(
            f"Soil is acidic with a pH of {ph:.1f}; apply agricultural lime and biochar to balance acidity."
        )
    elif ph > 7.5:
        issues.append(
            f"Soil is alkaline with a pH of {ph:.1f}; apply organic gypsum and well-cured compost to balance it."
        )

    if not issues:
        return (
            f"Your soil nutrients and pH of {ph:.1f} are in the optimal organic range. "
            f"Nitrogen is {int(round(nitrogen))}, phosphorus is {int(round(phosphorus))}, "
            f"and potassium is {int(round(potassium))} parts per million."
        )
    return " ".join(issues)


def split_spoken_sentences(text: str) -> List[str]:
    """Splits spoken advisory text into sentences without breaking decimal numbers."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?।])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _build_telugu_scripts(
    *,
    loc_adv: Dict[str, str],
    is_healthy: bool,
    confidence: float,
    irrig_res: Dict[str, Any],
    yield_res: Dict[str, Any],
    sust_res: Dict[str, Any],
    soil_values: Dict[str, float],
    area_hectares: float,
) -> Dict[str, str]:
    crop_name = loc_adv.get("crop", "")
    disease_name = loc_adv.get("disease", "")
    cond_type = loc_adv.get("type", "")
    symptoms = loc_adv.get("symptoms", "")
    fertilizer = loc_adv.get("organic_fertilizer", "")
    pesticide = loc_adv.get("bio_pesticide", "")
    bio_agent = loc_adv.get("bio_agent", "")
    cultural = loc_adv.get("cultural_practices", "")

    if is_healthy:
        diag = f"రైతు సోదరులకు శుభవార్త. మీ {crop_name} పంట ఆకులు {confidence:.1f} శాతం నమ్మకంతో ఆరోగ్యంగా ఉన్నాయి."
        treat = f"మరింత బలంగా పెరగడానికి, {fertilizer} రసాయన మందులు అవసరం లేదు. {pesticide}"
    else:
        diag = f"రైతు సోదరులకు ముఖ్య గమనిక. మీ {crop_name} పంటలో {disease_name} ({cond_type}) {confidence:.1f} శాతం నమ్మకంతో గుర్తించబడింది."
        treat = f"సేంద్రియ చికిత్స కోసం, {pesticide} అలాగే పంట బలం కోసం, {fertilizer}"

    liters_ha = int(irrig_res.get("liters_per_hectare", 0))
    total_liters = int(irrig_res.get("total_liters_needed", 0))
    water_saved_pct = irrig_res.get("water_saved_pct", 0)
    urgency = irrig_res.get("urgency", "Normal")
    timing = farmer_remedies_i18n.get_localized_timing(irrig_res.get("timing_schedule", ""), "te")
    eff_moisture = irrig_res.get("effective_moisture_pct", soil_values.get("moisture", 50.0))

    if urgency == "High":
        irrig = f"నీటి హెచ్చరిక: నేలలో తేమ తక్కువగా {eff_moisture:.0f} శాతం ఉంది. హెక్టారుకు {liters_ha:,} లీటర్లు, అంటే మీ {area_hectares:g} హెక్టార్ల పొలానికి మొత్తం {total_liters:,} లీటర్ల నీరు వెంటనే అందించండి. {timing}"
    elif urgency == "Medium":
        irrig = f"నీటిపారుదల సలహా: నేలలో తేమ {eff_moisture:.0f} శాతం ఉంది. హెక్టారుకు {liters_ha:,} లీటర్లు, మొత్తం {total_liters:,} లీటర్ల డ్రిప్ నీరు అందించండి. {timing}"
    else:
        irrig = f"నేలలో తేమ {eff_moisture:.0f} శాతంతో సరైన స్థితిలో ఉంది, కాబట్టి ఇప్పుడు నీరు పెట్టాల్సిన అవసరం లేదు. {timing}"

    n = float(soil_values.get("nitrogen", 200.0))
    p = float(soil_values.get("phosphorus", 45.0))
    k = float(soil_values.get("potassium", 195.0))
    ph = float(soil_values.get("ph", 6.6))
    soil_parts = []
    if n < 160:
        soil_parts.append(f"నత్రజని {int(round(n))}గా తక్కువగా ఉంది, కాబట్టి వానపాముల ఎరువు లేదా జీవామృతం వేయండి.")
    elif n > 280:
        soil_parts.append(f"నత్రజని {int(round(n))}గా ఎక్కువగా ఉంది, ప్రస్తుతానికి అదనపు నత్రజని వేయకండి.")
    if p < 30:
        soil_parts.append(f"భాస్వరం {int(round(p))}గా తక్కువగా ఉంది, రాక్ ఫాస్ఫేట్ మరియు పి.ఎస్.బి వేయండి.")
    if k < 150:
        soil_parts.append(f"పొటాషియం {int(round(k))}గా తక్కువగా ఉంది, కట్టె బూడిద లేదా పొటాష్ జీవ ఎరువు వాడండి.")
    if ph < 6.0:
        soil_parts.append(f"నేల pH {ph:.1f}గా ఆమ్లంగా ఉంది, దీనిని సరిచేయడానికి సున్నం మరియు బయోచార్ వేయండి.")
    elif ph > 7.5:
        soil_parts.append(f"నేల pH {ph:.1f}గా క్షారంగా ఉంది, జిప్సం మరియు సేంద్రియ కంపోస్ట్ వేయండి.")
    if not soil_parts:
        soil_advice = f"నేల పోషకాలు మరియు pH {ph:.1f} సరైన సేంద్రియ స్థాయిలో ఉన్నాయి."
    else:
        soil_advice = " ".join(soil_parts)

    total_yield = yield_res.get("total_farm_yield_tons", 0)
    yield_per_ha = yield_res.get("yield_per_hectare_tons", 0)
    sust_score = int(sust_res.get("sustainability_score", 0))
    carbon_saved = sust_res.get("carbon_saved_kg_co2e", 0)

    yield_str = f"మీ పొలం అంచనా దిగుబడి {total_yield} టన్నులు, అంటే హెక్టారుకు {yield_per_ha} టన్నులు వస్తుంది."
    sust_str = f"మీ పొలం స్థిరత్వ స్కోరు 100కి {sust_score}గా ఉంది మరియు {water_saved_pct} శాతం నీరు, {carbon_saved:,.0f} కిలోల కార్బన్ ఉద్గారాలు ఆదా అవుతున్నాయి."

    return {
        "quick": " ".join([diag, treat, irrig, soil_advice, yield_str]),
        "full": " ".join([
            diag,
            f"లక్షణాలు: {symptoms}" if symptoms else "",
            f"జీవ క్రిమిసంహారకం: {pesticide}" if pesticide else "",
            f"సేంద్రియ ఎరువు: {fertilizer}" if fertilizer else "",
            f"జీవ నియంత్రణ: {bio_agent}" if bio_agent else "",
            f"సాగు పద్ధతులు: {cultural}" if cultural else "",
            irrig,
            soil_advice,
            yield_str,
            sust_str,
        ]).strip(),
        "treatment": " ".join([
            diag,
            f"లక్షణాలు: {symptoms}" if symptoms else "",
            f"జీవ క్రిమిసంహారకం: {pesticide}" if pesticide else "",
            f"సేంద్రియ ఎరువు: {fertilizer}" if fertilizer else "",
            f"జీవ నియంత్రణ: {bio_agent}" if bio_agent else "",
            f"సాగు పద్ధతులు: {cultural}" if cultural else "",
        ]).strip(),
        "irrigation_soil": " ".join([irrig, soil_advice, yield_str, sust_str]).strip(),
    }


def _build_hindi_scripts(
    *,
    loc_adv: Dict[str, str],
    is_healthy: bool,
    confidence: float,
    irrig_res: Dict[str, Any],
    yield_res: Dict[str, Any],
    sust_res: Dict[str, Any],
    soil_values: Dict[str, float],
    area_hectares: float,
) -> Dict[str, str]:
    crop_name = loc_adv.get("crop", "")
    disease_name = loc_adv.get("disease", "")
    cond_type = loc_adv.get("type", "")
    symptoms = loc_adv.get("symptoms", "")
    fertilizer = loc_adv.get("organic_fertilizer", "")
    pesticide = loc_adv.get("bio_pesticide", "")
    bio_agent = loc_adv.get("bio_agent", "")
    cultural = loc_adv.get("cultural_practices", "")

    if is_healthy:
        diag = f"किसान भाइयों के लिए शुभ समाचार। आपकी {crop_name} फसल की पत्तियाँ {confidence:.1f} प्रतिशत विश्वास के साथ स्वस्थ हैं।"
        treat = f"अच्छी बढ़वार के लिए {fertilizer} {pesticide}"
    else:
        diag = f"किसान भाइयों ध्यान दें। आपकी {crop_name} फसल में {disease_name} ({cond_type}) {confidence:.1f} प्रतिशत विश्वास के साथ पहचाना गया है।"
        treat = f"जैविक उपचार के लिए {pesticide} साथ ही फसल की मजबूती के लिए {fertilizer}"

    liters_ha = int(irrig_res.get("liters_per_hectare", 0))
    total_liters = int(irrig_res.get("total_liters_needed", 0))
    water_saved_pct = irrig_res.get("water_saved_pct", 0)
    urgency = irrig_res.get("urgency", "Normal")
    timing = farmer_remedies_i18n.get_localized_timing(irrig_res.get("timing_schedule", ""), "hi")
    eff_moisture = irrig_res.get("effective_moisture_pct", soil_values.get("moisture", 50.0))

    if urgency == "High":
        irrig = f"सिंचाई चेतावनी: मिट्टी में नमी कम होकर {eff_moisture:.0f} प्रतिशत है। प्रति हेक्टेयर {liters_ha:,} लीटर, यानी आपके {area_hectares:g} हेक्टेयर खेत में कुल {total_liters:,} लीटर पानी तुरंत दें। {timing}"
    elif urgency == "Medium":
        irrig = f"सिंचाई सलाह: मिट्टी की नमी {eff_moisture:.0f} प्रतिशत है। प्रति हेक्टेयर {liters_ha:,} लीटर और कुल {total_liters:,} लीटर ड्रिप सिंचाई करें। {timing}"
    else:
        irrig = f"मिट्टी में नमी {eff_moisture:.0f} प्रतिशत के साथ उचित स्तर पर है, अभी सिंचाई की आवश्यकता नहीं है। {timing}"

    n = float(soil_values.get("nitrogen", 200.0))
    p = float(soil_values.get("phosphorus", 45.0))
    k = float(soil_values.get("potassium", 195.0))
    ph = float(soil_values.get("ph", 6.6))
    soil_parts = []
    if n < 160:
        soil_parts.append(f"नाइट्रोजन {int(round(n))} पर कम है, इसलिए वर्मीकम्पोस्ट या जीवामृत डालें।")
    elif n > 280:
        soil_parts.append(f"नाइट्रोजन {int(round(n))} पर अधिक है, अभी अतिरिक्त नाइट्रोजन न डालें।")
    if p < 30:
        soil_parts.append(f"फॉस्फोरस {int(round(p))} पर कम है, रॉक फॉस्फेट और पीएसबी डालें।")
    if k < 150:
        soil_parts.append(f"पोटैशियम {int(round(k))} पर कम है, लकड़ी की राख या पोटाश जैव उर्वरक डालें।")
    if ph < 6.0:
        soil_parts.append(f"मिट्टी का पीएच {ph:.1f} अम्लीय है, सुधार के लिए कृषि चूना और बायोचार डालें।")
    elif ph > 7.5:
        soil_parts.append(f"मिट्टी का पीएच {ph:.1f} क्षारीय है, जिप्सम और जैविक खाद डालें।")
    if not soil_parts:
        soil_advice = f"आपकी मिट्टी के पोषक तत्व और पीएच {ph:.1f} उचित जैविक सीमा में हैं।"
    else:
        soil_advice = " ".join(soil_parts)

    total_yield = yield_res.get("total_farm_yield_tons", 0)
    yield_per_ha = yield_res.get("yield_per_hectare_tons", 0)
    sust_score = int(sust_res.get("sustainability_score", 0))
    carbon_saved = sust_res.get("carbon_saved_kg_co2e", 0)

    yield_str = f"आपके खेत की अनुमानित उपज {total_yield} टन, यानी {yield_per_ha} टन प्रति हेक्टेयर है।"
    sust_str = f"आपके खेत का स्थिरता स्कोर 100 में से {sust_score} है, जिससे {water_saved_pct} प्रतिशत पानी और {carbon_saved:,.0f} किलोग्राम कार्बन की बचत हो रही है।"

    return {
        "quick": " ".join([diag, treat, irrig, soil_advice, yield_str]),
        "full": " ".join([
            diag,
            f"लक्षण: {symptoms}" if symptoms else "",
            f"जैव कीटनाशक: {pesticide}" if pesticide else "",
            f"जैविक खाद: {fertilizer}" if fertilizer else "",
            f"जैव नियंत्रण: {bio_agent}" if bio_agent else "",
            f"खेती के तरीके: {cultural}" if cultural else "",
            irrig,
            soil_advice,
            yield_str,
            sust_str,
        ]).strip(),
        "treatment": " ".join([
            diag,
            f"लक्षण: {symptoms}" if symptoms else "",
            f"जैव कीटनाशक: {pesticide}" if pesticide else "",
            f"जैविक खाद: {fertilizer}" if fertilizer else "",
            f"जैव नियंत्रण: {bio_agent}" if bio_agent else "",
            f"खेती के तरीके: {cultural}" if cultural else "",
        ]).strip(),
        "irrigation_soil": " ".join([irrig, soil_advice, yield_str, sust_str]).strip(),
    }


def build_farmer_voice_scripts(
    *,
    crop_display: str,
    disease_display: str,
    is_healthy: bool,
    confidence: float,
    adv_info: Dict[str, Any],
    irrig_res: Dict[str, Any],
    yield_res: Dict[str, Any],
    sust_res: Dict[str, Any],
    soil_values: Dict[str, float],
    area_hectares: float,
    language_name: str = "English",
    selected_mode: Optional[str] = None,
    diagnosed_class: str = "",
) -> Dict[str, str]:
    """
    Builds farmer-friendly spoken scripts in four focused modes and localizes
    into the farmer's selected language (English, Telugu, Hindi, Tamil, Kannada, Marathi).
    """
    lang_code = farmer_i18n.get_lang_meta(language_name)["code"]
    if lang_code == "te" and diagnosed_class:
        loc_adv = farmer_i18n.get_localized_advisory(diagnosed_class, adv_info, language_name, clean_text_for_speech)
        return _build_telugu_scripts(
            loc_adv=loc_adv,
            is_healthy=is_healthy,
            confidence=confidence,
            irrig_res=irrig_res,
            yield_res=yield_res,
            sust_res=sust_res,
            soil_values=soil_values,
            area_hectares=area_hectares,
        )
    if lang_code == "hi" and diagnosed_class:
        loc_adv = farmer_i18n.get_localized_advisory(diagnosed_class, adv_info, language_name, clean_text_for_speech)
        return _build_hindi_scripts(
            loc_adv=loc_adv,
            is_healthy=is_healthy,
            confidence=confidence,
            irrig_res=irrig_res,
            yield_res=yield_res,
            sust_res=sust_res,
            soil_values=soil_values,
            area_hectares=area_hectares,
        )
    crop_name = clean_text_for_speech(adv_info.get("crop") or crop_display)
    friendly_disease = clean_text_for_speech(_simplify_disease_name(adv_info.get("disease", disease_display)))
    symptoms = clean_text_for_speech(adv_info.get("symptoms", ""))
    fertilizer = clean_text_for_speech(adv_info.get("organic_fertilizer", ""))
    pesticide = clean_text_for_speech(adv_info.get("bio_pesticide", ""))
    bio_agent = clean_text_for_speech(adv_info.get("bio_agent", ""))
    cultural = clean_text_for_speech(adv_info.get("cultural_practices", ""))

    if is_healthy:
        diagnosis_sentence = (
            f"Good news for your {crop_name} crop. "
            f"The leaf scan shows healthy foliage with {confidence:.1f} percent confidence."
        )
        preventive_pest = re.sub(
            r"^(?:None\s+(?:needed|required)|No\s+pesticide\s+(?:needed|required))\.\s*",
            "",
            pesticide,
            flags=re.IGNORECASE,
        ).strip()
        if preventive_pest:
            treatment_action = (
                f"No curative pesticide is needed; for preventive care, {preventive_pest} "
                f"To keep growth strong, apply {fertilizer}"
            )
        else:
            treatment_action = f"No pesticide is needed. To keep growth strong, apply {fertilizer}"
    else:
        condition_type = clean_text_for_speech(adv_info.get("type", ""))
        type_phrase = f" This is a {condition_type.lower()} issue." if condition_type else ""
        diagnosis_sentence = (
            f"Attention farmer. Your {crop_name} crop scan detected {friendly_disease} "
            f"with {confidence:.1f} percent confidence.{type_phrase}"
        )
        treatment_action = (
            f"Recommended organic treatment: apply {pesticide} "
            f"Also nourish the crop with {fertilizer}"
        )

    liters_ha = int(irrig_res.get("liters_per_hectare", 0))
    total_liters = int(irrig_res.get("total_liters_needed", 0))
    water_saved_pct = irrig_res.get("water_saved_pct", 0)
    urgency = irrig_res.get("urgency", "Normal")
    timing = clean_text_for_speech(irrig_res.get("timing_schedule", ""))
    eff_moisture = irrig_res.get("effective_moisture_pct", soil_values.get("moisture", 50.0))

    if urgency == "High":
        irrigation_quick = (
            f"Water alert: soil moisture is low at {eff_moisture:.0f} percent. "
            f"Irrigate immediately with {liters_ha:,} liters per hectare, "
            f"which is {total_liters:,} liters in total for your {area_hectares:g} hectare farm. {timing}"
        )
    elif urgency == "Medium":
        irrigation_quick = (
            f"Irrigation advice: effective moisture is {eff_moisture:.0f} percent. "
            f"Schedule drip irrigation of {liters_ha:,} liters per hectare, "
            f"totaling {total_liters:,} liters for your farm. {timing}"
        )
    else:
        irrigation_quick = (
            f"Soil moisture is optimal at {eff_moisture:.0f} percent, so no immediate irrigation is needed. {timing}"
        )

    soil_advice = _format_nutrient_advice(
        nitrogen=float(soil_values.get("nitrogen", 200.0)),
        phosphorus=float(soil_values.get("phosphorus", 45.0)),
        potassium=float(soil_values.get("potassium", 195.0)),
        ph=float(soil_values.get("ph", 6.6)),
    )

    total_yield = yield_res.get("total_farm_yield_tons", 0)
    yield_per_ha = yield_res.get("yield_per_hectare_tons", 0)
    sust_score = int(sust_res.get("sustainability_score", 0))
    carbon_saved = sust_res.get("carbon_saved_kg_co2e", 0)

    yield_sentence = (
        f"Expected farm yield is {total_yield} tonnes, or {yield_per_ha} tonnes per hectare."
    )
    sust_sentence = (
        f"Your farm sustainability score is {sust_score} out of 100, "
        f"saving {carbon_saved:,.0f} kilograms of carbon dioxide equivalent and {water_saved_pct} percent water compared to flood irrigation."
    )

    en_scripts = {
        "quick": re.sub(
            r"\s{2,}",
            " ",
            " ".join([diagnosis_sentence, treatment_action, irrigation_quick, soil_advice, yield_sentence]),
        ).strip(),
        "full": re.sub(
            r"\s{2,}",
            " ",
            " ".join(
                [
                    diagnosis_sentence,
                    f"Observed signs: {symptoms}" if symptoms else "",
                    f"Bio-pesticide recommendation: {pesticide}" if pesticide else "",
                    f"Organic compost and fertilizer: {fertilizer}" if fertilizer else "",
                    f"Biological control support: {bio_agent}" if bio_agent else "",
                    f"Best field practice: {cultural}" if cultural else "",
                    irrigation_quick,
                    soil_advice,
                    yield_sentence,
                    sust_sentence,
                ]
            ),
        ).strip(),
        "treatment": re.sub(
            r"\s{2,}",
            " ",
            " ".join(
                [
                    diagnosis_sentence,
                    f"Observed signs: {symptoms}" if symptoms else "",
                    f"Bio-pesticide recommendation: {pesticide}" if pesticide else "",
                    f"Organic fertilizer and compost: {fertilizer}" if fertilizer else "",
                    f"Recommended bio-control agent: {bio_agent}" if bio_agent else "",
                    f"Farm management practice: {cultural}" if cultural else "",
                ]
            ),
        ).strip(),
        "irrigation_soil": re.sub(
            r"\s{2,}",
            " ",
            " ".join([irrigation_quick, soil_advice, yield_sentence, sust_sentence]),
        ).strip(),
    }

    lang_code = farmer_i18n.get_lang_meta(language_name)["code"]
    if lang_code == "en":
        return en_scripts

    if selected_mode and selected_mode in en_scripts:
        translated_scripts = dict(en_scripts)
        translated_scripts[selected_mode] = farmer_i18n.translate_text(en_scripts[selected_mode], lang_code)
        return translated_scripts

    keys = list(en_scripts.keys())
    translated_vals = farmer_i18n.translate_texts_batch(tuple(en_scripts[k] for k in keys), lang_code)
    return dict(zip(keys, translated_vals))


@st.cache_data(show_spinner=False, ttl=86400)
def synthesize_speech_mp3(
    text: str,
    gtts_lang: str,
    gtts_tld: str = "com",
    slow: bool = False,
) -> Optional[bytes]:
    """Generates MP3 speech bytes in the target language using gTTS."""
    if not text or not HAS_GTTS:
        return None
    try:
        buf = io.BytesIO()
        tts = gTTS(text=text, lang=gtts_lang, tld=gtts_tld, slow=slow)
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception:
        return None


def _render_browser_speech_fallback(
    script_text: str,
    bcp47_lang: str,
    slow: bool = False,
    auto_play: bool = False,
) -> None:
    """Offline fallback player using browser Web Speech API when gTTS is unreachable."""
    sentences = split_spoken_sentences(script_text)
    payload = {
        "sentences": sentences,
        "lang": bcp47_lang,
        "rate": 0.85 if slow else 1.0,
        "autoPlay": bool(auto_play),
        "hash": hashlib.sha256(f"{bcp47_lang}:{script_text}".encode("utf-8")).hexdigest()[:12],
    }
    payload_json = json.dumps(payload)

    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  body {{ margin: 0; padding: 0; background: transparent; }}
  .fb-wrap {{
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: #fffbeb; border: 1px solid #fcd34d; border-radius: 8px; padding: 8px 10px;
  }}
  .btn {{
    border: none; border-radius: 6px; padding: 6px 12px; font-size: 12.5px;
    font-weight: 700; cursor: pointer; color: #fff;
  }}
  .btn-play {{ background: #15803d; }}
  .btn-stop {{ background: #dc2626; }}
  .note {{ font-size: 12px; color: #78350f; font-weight: 600; }}
</style>
</head>
<body>
<div class="fb-wrap">
  <button id="playBtn" class="btn btn-play" type="button">▶ Listen (Browser Voice)</button>
  <button id="stopBtn" class="btn btn-stop" type="button">⏹ Stop</button>
  <span id="statusText" class="note">Offline browser voice ({bcp47_lang})</span>
</div>
<script>
(function() {{
  const DATA = {payload_json};
  const synth = window.speechSynthesis;
  const playBtn = document.getElementById("playBtn");
  const stopBtn = document.getElementById("stopBtn");
  const statusText = document.getElementById("statusText");
  let token = 0;

  if (!synth || typeof SpeechSynthesisUtterance === "undefined") {{
    playBtn.disabled = true;
    statusText.textContent = "Speech synthesis unavailable offline in this browser.";
    return;
  }}

  try {{ synth.cancel(); }} catch (e) {{}}

  function speakSeq(idx, myToken) {{
    if (myToken !== token || idx >= DATA.sentences.length) {{
      if (myToken === token) statusText.textContent = "Finished ✔";
      return;
    }}
    const voices = synth.getVoices() || [];
    const targetPrefix = DATA.lang.toLowerCase().split("-")[0];
    const match = voices.find(v => (v.lang || "").toLowerCase() === DATA.lang.toLowerCase())
      || voices.find(v => (v.lang || "").toLowerCase().startsWith(targetPrefix));

    if (!match && targetPrefix !== "en") {{
      statusText.textContent = "No offline " + DATA.lang + " voice installed in this browser (connect internet for cloud voice).";
      return;
    }}

    statusText.textContent = "Speaking " + (idx + 1) + " / " + DATA.sentences.length;
    const utter = new SpeechSynthesisUtterance(DATA.sentences[idx]);
    utter.lang = DATA.lang;
    utter.rate = DATA.rate;
    if (match) utter.voice = match;
    utter.onend = () => speakSeq(idx + 1, myToken);
    synth.speak(utter);
  }}

  playBtn.addEventListener("click", () => {{
    token++;
    try {{ synth.cancel(); }} catch (e) {{}}
    speakSeq(0, token);
  }});
  stopBtn.addEventListener("click", () => {{
    token++;
    try {{ synth.cancel(); }} catch (e) {{}}
    statusText.textContent = "Stopped";
  }});
  if (DATA.autoPlay) {{
    setTimeout(() => {{ token++; speakSeq(0, token); }}, 180);
  }}
}})();
</script>
</body>
</html>
"""
    components.html(html, height=56)


def render_farmer_voice_player(
    *,
    crop_display: str,
    disease_display: str,
    is_healthy: bool,
    confidence: float,
    adv_info: Dict[str, Any],
    irrig_res: Dict[str, Any],
    yield_res: Dict[str, Any],
    sust_res: Dict[str, Any],
    soil_values: Dict[str, float],
    area_hectares: float,
    language_name: str,
    auto_play: bool = False,
    diagnosed_class: str = "",
) -> None:
    """
    Renders the multilingual Farmer Voice-Over Assistant card inside the dashboard.
    Generates real MP3 audio in the farmer's selected language (e.g., Telugu, Hindi,
    Tamil, Kannada, Marathi, English) with live translated text preview.
    """
    ui = farmer_i18n.get_ui_strings(language_name)
    meta = farmer_i18n.get_lang_meta(language_name)

    mode_options = {
        "quick": ui["mode_quick"],
        "full": ui["mode_full"],
        "treatment": ui["mode_treatment"],
        "irrigation_soil": ui["mode_irrigation"],
    }
    mode_keys = list(mode_options.keys())

    st.markdown(
        f"""
        <div style="background: linear-gradient(135deg, #f0fdf4 0%, #ecfeff 100%);
                    border: 1.5px solid #86efac; border-radius: 12px 12px 0 0;
                    padding: 0.7rem 1rem; margin-top: 0.2rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <span style="font-weight:800; font-size:0.98rem; color:#14532d;">
                    {ui['voice_header']}
                </span>
                <span style="background:#15803d; color:#ffffff; padding:2px 10px; border-radius:999px;
                             font-size:0.75rem; font-weight:700;">
                    {meta['native_label']} ({meta['bcp47']})
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        vc1, vc2, vc3 = st.columns([1.8, 1.0, 1.0])
        with vc1:
            selected_mode = st.radio(
                ui["voice_mode_label"],
                mode_keys,
                format_func=lambda k: mode_options[k],
                horizontal=True,
                key="voice_advisory_mode",
            )
        with vc2:
            slow_voice = st.checkbox(
                ui["slow_clear"],
                value=False,
                key="voice_slow_clear",
            )
        with vc3:
            def _sync_auto_from_box():
                st.session_state["sidebar_auto_speak"] = st.session_state.get("voice_auto_play_box", False)

            auto_play_local = st.checkbox(
                ui["auto_speak"],
                value=auto_play,
                key="voice_auto_play_box",
                on_change=_sync_auto_from_box,
            )

        scripts = build_farmer_voice_scripts(
            crop_display=crop_display,
            disease_display=disease_display,
            is_healthy=is_healthy,
            confidence=confidence,
            adv_info=adv_info,
            irrig_res=irrig_res,
            yield_res=yield_res,
            sust_res=sust_res,
            soil_values=soil_values,
            area_hectares=area_hectares,
            language_name=language_name,
            selected_mode=selected_mode,
            diagnosed_class=diagnosed_class,
        )
        spoken_text = scripts[selected_mode]

        mp3_bytes = synthesize_speech_mp3(
            spoken_text,
            gtts_lang=meta["gtts_lang"],
            gtts_tld=meta["gtts_tld"],
            slow=slow_voice,
        )

        if mp3_bytes:
            aud_col, dl_col = st.columns([4.2, 1.0])
            with aud_col:
                st.audio(mp3_bytes, format="audio/mp3", autoplay=auto_play_local)
            with dl_col:
                st.download_button(
                    label="⬇️ MP3",
                    data=mp3_bytes,
                    file_name=f"greenai_advice_{meta['code']}_{selected_mode}.mp3",
                    mime="audio/mp3",
                    use_container_width=True,
                )
        else:
            st.caption(ui["audio_offline_fallback"])
            _render_browser_speech_fallback(
                spoken_text,
                bcp47_lang=meta["bcp47"],
                slow=slow_voice,
                auto_play=auto_play_local,
            )

        st.markdown(
            f"""
            <div style="background:#f8fafc; border:1px solid #d1fae5; border-radius:8px;
                        padding:0.65rem 0.85rem; font-size:0.86rem; line-height:1.55; color:#1e293b;">
                <div style="font-size:0.75rem; font-weight:700; color:#15803d; margin-bottom:0.25rem;">
                    🗣️ {ui['script_caption']} ({meta['native_label']}):
                </div>
                {spoken_text}
            </div>
            """,
            unsafe_allow_html=True,
        )
